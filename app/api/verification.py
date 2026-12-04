"""
Verification Management endpoints — Section 14.
Updated to handle FACE_TOO_FAR, FACE_TOO_CLOSE, and SPOOF_DETECTED
error codes from face_service, returning them as verification statuses.
"""
from fastapi import APIRouter, Depends, HTTPException
from pymongo.database import Database

from app.db.session import get_db
from app.models.verification import new_verification_document
from app.models.enums import VerificationStatus, EnrollmentStatus, AuditEventType, LivenessStatus
from app.schemas.verification import VerifyFaceRequest, VerifyFaceResponse, VerificationRecord
from app.services.face_service import FaceValidationError, compare_faces
from app.services.audit_service import log_event
from app.api.liveness import get_session_status, clear_session

router = APIRouter(prefix="/verifications", tags=["Verification"])

# Maps FaceValidationError reason strings to VerificationStatus enum values.
FACE_ERROR_STATUS_MAP = {
    "NO_FACE_FOUND": VerificationStatus.NO_FACE_FOUND,
    "MULTIPLE_FACES": VerificationStatus.MULTIPLE_FACES,
    "LOW_QUALITY_IMAGE": VerificationStatus.LOW_QUALITY_IMAGE,
    "INVALID_IMAGE": VerificationStatus.INVALID_IMAGE,
    "FACE_TOO_FAR": VerificationStatus.FACE_TOO_FAR,
    "FACE_TOO_CLOSE": VerificationStatus.FACE_TOO_CLOSE,
    "SPOOF_DETECTED": VerificationStatus.SPOOF_DETECTED,
}


@router.post("", response_model=VerifyFaceResponse)
def verify_face(payload: VerifyFaceRequest, db: Database = Depends(get_db)):
    """Section 8.1: full verification flow (Steps 1-6)."""
    if payload.enrollmentId:
        enrollment = db["enrollments"].find_one({"enrollmentId": payload.enrollmentId})
    elif payload.personId:
        enrollment = db["enrollments"].find_one({"personId": payload.personId})
    else:
        raise HTTPException(status_code=400, detail="personId or enrollmentId is required")

    log_event(
        db,
        event_type=AuditEventType.VERIFICATION_ATTEMPTED,
        person_id=payload.personId or "UNKNOWN",
        action_details="Verification attempt initiated",
        performed_by=payload.personId or "UNKNOWN",
    )

    if not enrollment or enrollment.get("enrollmentStatus") != EnrollmentStatus.ENROLLED.value:
        return _build_failure_response(db, None, payload.personId, VerificationStatus.NOT_ENROLLED)

    # Liveness gate — Section 9.
    if payload.sessionId:
        liveness_status = get_session_status(payload.sessionId)
        if liveness_status != LivenessStatus.PASSED:
            clear_session(payload.sessionId)
            return _build_failure_response(
                db, enrollment, payload.personId, VerificationStatus.LIVENESS_FAILED
            )
        clear_session(payload.sessionId)

    try:
        confidence_score, is_match = compare_faces(enrollment["faceTemplate"], payload.image)
    except FaceValidationError as e:
        verification_status = FACE_ERROR_STATUS_MAP.get(e.reason, VerificationStatus.SYSTEM_ERROR)
        return _build_failure_response(
            db, enrollment, payload.personId, verification_status,
            confidence_score=0.0, failure_reason=e.message or e.reason
        )

    verification_status = VerificationStatus.VERIFIED if is_match else VerificationStatus.FAILED
    failure_reason = None if is_match else "Face mismatch"

    verification_doc = new_verification_document(
        enrollment_id=enrollment["enrollmentId"],
        person_id=enrollment["personId"],
        status=verification_status,
        confidence_score=confidence_score,
        failure_reason=failure_reason,
    )
    db["verifications"].insert_one(verification_doc)

    log_event(
        db,
        event_type=AuditEventType.VERIFICATION_SUCCESSFUL if is_match else AuditEventType.VERIFICATION_FAILED,
        person_id=enrollment["personId"],
        action_details=f"Verification {verification_doc['verificationId']}: {verification_status.value}",
        performed_by=enrollment["personId"],
    )

    return VerifyFaceResponse(
        verificationId=verification_doc["verificationId"],
        status=VerificationStatus(verification_doc["verificationStatus"]),
        confidenceScore=verification_doc["confidenceScore"],
        failureReason=verification_doc["failureReason"],
        timestamp=verification_doc["verificationTimestamp"],
    )


def _build_failure_response(db, enrollment, person_id, status: VerificationStatus,
                             confidence_score: float = 0.0, failure_reason: str = None):
    verification_doc = new_verification_document(
        enrollment_id=enrollment["enrollmentId"] if enrollment else "NONE",
        person_id=person_id or "UNKNOWN",
        status=status,
        confidence_score=confidence_score,
        failure_reason=failure_reason or status.value,
    )
    db["verifications"].insert_one(verification_doc)

    log_event(
        db,
        event_type=AuditEventType.VERIFICATION_REJECTED,
        person_id=person_id or "UNKNOWN",
        action_details=f"Verification rejected: {status.value}",
        performed_by=person_id or "UNKNOWN",
    )

    return VerifyFaceResponse(
        verificationId=verification_doc["verificationId"],
        status=VerificationStatus(verification_doc["verificationStatus"]),
        confidenceScore=verification_doc["confidenceScore"],
        failureReason=verification_doc["failureReason"],
        timestamp=verification_doc["verificationTimestamp"],
    )


@router.get("/{verification_id}", response_model=VerificationRecord)
def get_verification_result(verification_id: str, db: Database = Depends(get_db)):
    verification = db["verifications"].find_one({"verificationId": verification_id})
    if not verification:
        raise HTTPException(status_code=404, detail="Verification not found")
    return verification


@router.get("/history/{person_id}", response_model=list[VerificationRecord])
def get_verification_history(person_id: str, db: Database = Depends(get_db)):
    return list(db["verifications"].find({"personId": person_id}))
