"""
Public Attendance API — a separate, reusable endpoint designed for
third-party applications (e.g. an attendance/HR system) to verify
a person's identity and determine whether they can punch in.

This endpoint is intentionally kept separate from the internal
/verifications endpoint so that:
- External apps get a clean, stable contract with a purpose-built response shape
- The internal verification API can change independently
- Access can be restricted/rate-limited per Section 22 (Integration Requirements)

Response always includes:
- enrollmentId      (if enrolled)
- personId          (always)
- isEnrolled        (bool)
- verificationStatus (full status string)
- canPunchIn        (bool — true only when VERIFIED)
- verificationId    (audit trail reference)
- timestamp
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from pymongo.database import Database
from typing import Optional

from app.db.session import get_db
from app.models.verification import new_verification_document
from app.models.enums import VerificationStatus, EnrollmentStatus, AuditEventType, LivenessStatus
from app.services.face_service import FaceValidationError, compare_faces
from app.services.audit_service import log_event
from app.api.liveness import get_session_status, clear_session

router = APIRouter(prefix="/public", tags=["Public API"])

FACE_ERROR_STATUS_MAP = {
    "NO_FACE_FOUND":    VerificationStatus.NO_FACE_FOUND,
    "MULTIPLE_FACES":   VerificationStatus.MULTIPLE_FACES,
    "LOW_QUALITY_IMAGE":VerificationStatus.LOW_QUALITY_IMAGE,
    "INVALID_IMAGE":    VerificationStatus.INVALID_IMAGE,
    "FACE_TOO_FAR":     VerificationStatus.FACE_TOO_FAR,
    "FACE_TOO_CLOSE":   VerificationStatus.FACE_TOO_CLOSE,
    "SPOOF_DETECTED":   VerificationStatus.SPOOF_DETECTED,
}


class PunchInRequest(BaseModel):
    personId: str
    sessionId: str   # liveness session that must have PASSED
    image: str       # base64-encoded verification photo


class PunchInResponse(BaseModel):
    personId: str
    enrollmentId: Optional[str] = None   # null if not enrolled
    isEnrolled: bool
    verificationStatus: str
    canPunchIn: bool
    verificationId: Optional[str] = None
    timestamp: datetime
    message: str     # human-readable summary for the consuming application


@router.post("/verify", response_model=PunchInResponse)
def public_verify(payload: PunchInRequest, db: Database = Depends(get_db)):
    """
    Public punch-in verification endpoint.

    Intended for consumption by external applications (attendance systems,
    access control, HR platforms). Accepts a personId, a passed liveness
    sessionId, and a base64 verification image. Returns a structured
    response indicating whether the person can punch in.

    canPunchIn is true if and only if:
    - The person has an ENROLLED record
    - Liveness session has PASSED
    - Face comparison returns VERIFIED
    """
    now = datetime.now(timezone.utc)

    # Step 1: look up enrollment.
    enrollment = db["enrollments"].find_one({"personId": payload.personId})
    is_enrolled = (
        enrollment is not None and
        enrollment.get("enrollmentStatus") == EnrollmentStatus.ENROLLED.value
    )

    log_event(
        db,
        event_type=AuditEventType.VERIFICATION_ATTEMPTED,
        person_id=payload.personId,
        action_details="Public punch-in verification attempt",
        performed_by=payload.personId,
    )

    # Step 2: check enrollment exists.
    if not is_enrolled:
        return PunchInResponse(
            personId=payload.personId,
            enrollmentId=None,
            isEnrolled=False,
            verificationStatus=VerificationStatus.NOT_ENROLLED.value,
            canPunchIn=False,
            verificationId=None,
            timestamp=now,
            message="Person is not enrolled. Punch-in denied.",
        )

    # Step 3: check liveness passed.
    liveness_status = get_session_status(payload.sessionId)
    if liveness_status != LivenessStatus.PASSED:
        clear_session(payload.sessionId)
        verification_doc = new_verification_document(
            enrollment_id=enrollment["enrollmentId"],
            person_id=payload.personId,
            status=VerificationStatus.LIVENESS_FAILED,
            confidence_score=0.0,
            failure_reason="Liveness check did not pass",
        )
        db["verifications"].insert_one(verification_doc)
        log_event(
            db,
            event_type=AuditEventType.VERIFICATION_REJECTED,
            person_id=payload.personId,
            action_details="Public punch-in rejected: liveness not passed",
            performed_by=payload.personId,
        )
        return PunchInResponse(
            personId=payload.personId,
            enrollmentId=enrollment["enrollmentId"],
            isEnrolled=True,
            verificationStatus=VerificationStatus.LIVENESS_FAILED.value,
            canPunchIn=False,
            verificationId=verification_doc["verificationId"],
            timestamp=now,
            message="Liveness check did not pass. Punch-in denied.",
        )

    clear_session(payload.sessionId)

    # Step 4: run face comparison.
    try:
        confidence_score, is_match = compare_faces(
            enrollment["faceTemplate"], payload.image
        )
    except FaceValidationError as e:
        status = FACE_ERROR_STATUS_MAP.get(e.reason, VerificationStatus.SYSTEM_ERROR)
        verification_doc = new_verification_document(
            enrollment_id=enrollment["enrollmentId"],
            person_id=payload.personId,
            status=status,
            confidence_score=0.0,
            failure_reason=e.message or e.reason,
        )
        db["verifications"].insert_one(verification_doc)
        log_event(
            db,
            event_type=AuditEventType.VERIFICATION_REJECTED,
            person_id=payload.personId,
            action_details=f"Public punch-in rejected: {status.value}",
            performed_by=payload.personId,
        )
        return PunchInResponse(
            personId=payload.personId,
            enrollmentId=enrollment["enrollmentId"],
            isEnrolled=True,
            verificationStatus=status.value,
            canPunchIn=False,
            verificationId=verification_doc["verificationId"],
            timestamp=now,
            message=f"Verification failed: {e.message or e.reason}. Punch-in denied.",
        )

    # Step 5: build final result.
    verification_status = VerificationStatus.VERIFIED if is_match else VerificationStatus.FAILED
    can_punch_in = is_match  # VERIFIED = can punch in, anything else = cannot

    verification_doc = new_verification_document(
        enrollment_id=enrollment["enrollmentId"],
        person_id=payload.personId,
        status=verification_status,
        confidence_score=confidence_score,
        failure_reason=None if is_match else "Face mismatch",
    )
    db["verifications"].insert_one(verification_doc)

    log_event(
        db,
        event_type=AuditEventType.VERIFICATION_SUCCESSFUL if is_match else AuditEventType.VERIFICATION_FAILED,
        person_id=payload.personId,
        action_details=(
            f"Public punch-in {'approved' if is_match else 'denied'}: "
            f"confidence {confidence_score}"
        ),
        performed_by=payload.personId,
    )

    return PunchInResponse(
        personId=payload.personId,
        enrollmentId=enrollment["enrollmentId"],
        isEnrolled=True,
        verificationStatus=verification_status.value,
        canPunchIn=can_punch_in,
        verificationId=verification_doc["verificationId"],
        timestamp=verification_doc["verificationTimestamp"],
        message=(
            "Identity verified. Punch-in approved."
            if can_punch_in else
            "Face did not match enrolled record. Punch-in denied."
        ),
    )
