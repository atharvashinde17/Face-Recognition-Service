"""
Enrollment Management endpoints — Section 13.
Create, Update, Retrieve, Delete, Retrieve Status.
"""
from fastapi import APIRouter, Depends, HTTPException
from pymongo.database import Database

from app.db.session import get_db
from app.models.enrollment import new_enrollment_document
from app.models.enums import EnrollmentStatus, AuditEventType
from app.schemas.enrollment import (
    CreateEnrollmentRequest,
    CreateEnrollmentResponse,
    UpdateEnrollmentRequest,
    EnrollmentRecord,
    EnrollmentStatusResponse,
)
from app.services.face_service import FaceValidationError, generate_face_template
from app.services.audit_service import log_event

router = APIRouter(prefix="/enrollments", tags=["Enrollment"])


@router.post("", response_model=CreateEnrollmentResponse)
def create_enrollment(payload: CreateEnrollmentRequest, db: Database = Depends(get_db)):
    """Section 5.1: full enrollment flow (Steps 1-6)."""
    try:
        # generate_face_template now returns (embedding, captureMetadata) —
        # the metadata captures luminance/angle/shadow factors at enrollment time.
        face_template, capture_metadata = generate_face_template(payload.image)
    except FaceValidationError as e:
        return CreateEnrollmentResponse(
            success=False,
            enrollmentId="",
            status=EnrollmentStatus.FAILED,
            message=f"Enrollment failed: {e.reason}",
        )

    enrollment_doc = new_enrollment_document(
        person_id=payload.personId,
        person_name=payload.personName,
        organization_id=payload.organizationId,
        face_template=face_template,
        enrolled_by=payload.personId,  # swap for an authenticated admin/user id in production
        status=EnrollmentStatus.ENROLLED,
        capture_metadata=capture_metadata,
    )
    db["enrollments"].insert_one(enrollment_doc)

    log_event(
        db,
        event_type=AuditEventType.ENROLLMENT_CREATED,
        person_id=payload.personId,
        action_details=f"Enrollment {enrollment_doc['enrollmentId']} created",
        performed_by=payload.personId,
    )

    return CreateEnrollmentResponse(
        success=True,
        enrollmentId=enrollment_doc["enrollmentId"],
        status=EnrollmentStatus(enrollment_doc["enrollmentStatus"]),
        message="Enrollment completed successfully",
    )


@router.get("/all", response_model=list[EnrollmentRecord])
def list_enrollments(db: Database = Depends(get_db)):
    """
    Returns every enrollment record. Used by the viewer frontend to display
    stored enrollments, including the faceTemplate embedding, without needing
    mongosh or a separate database GUI tool.
    """
    return list(db["enrollments"].find())


@router.get("/{enrollment_id}", response_model=EnrollmentRecord)
def get_enrollment(enrollment_id: str, db: Database = Depends(get_db)):
    enrollment = db["enrollments"].find_one({"enrollmentId": enrollment_id})
    if not enrollment:
        raise HTTPException(status_code=404, detail="Enrollment not found")
    return enrollment


@router.get("/{enrollment_id}/status", response_model=EnrollmentStatusResponse)
def get_enrollment_status(enrollment_id: str, db: Database = Depends(get_db)):
    enrollment = db["enrollments"].find_one({"enrollmentId": enrollment_id})
    if not enrollment:
        raise HTTPException(status_code=404, detail="Enrollment not found")
    return EnrollmentStatusResponse(
        personId=enrollment["personId"],
        enrollmentId=enrollment["enrollmentId"],
        status=EnrollmentStatus(enrollment["enrollmentStatus"]),
    )


@router.put("/{enrollment_id}", response_model=EnrollmentRecord)
def update_enrollment(enrollment_id: str, payload: UpdateEnrollmentRequest, db: Database = Depends(get_db)):
    enrollment = db["enrollments"].find_one({"enrollmentId": enrollment_id})
    if not enrollment:
        raise HTTPException(status_code=404, detail="Enrollment not found")

    updates = {}
    if payload.personName is not None:
        updates["personName"] = payload.personName
    if payload.organizationId is not None:
        updates["organizationId"] = payload.organizationId
    if payload.image is not None:
        try:
            new_template, new_metadata = generate_face_template(payload.image)
            updates["faceTemplate"] = new_template
            updates["luminance"] = new_metadata.get("luminance")
            updates["faceAngleYaw"] = new_metadata.get("faceAngleYaw")
            updates["faceAngleRoll"] = new_metadata.get("faceAngleRoll")
            updates["shadowScore"] = new_metadata.get("shadowScore")
        except FaceValidationError as e:
            raise HTTPException(status_code=400, detail=f"Image validation failed: {e.reason}")

    if updates:
        from datetime import datetime, timezone
        updates["lastUpdatedOn"] = datetime.now(timezone.utc)
        db["enrollments"].update_one({"enrollmentId": enrollment_id}, {"$set": updates})

    log_event(
        db,
        event_type=AuditEventType.ENROLLMENT_UPDATED,
        person_id=enrollment["personId"],
        action_details=f"Enrollment {enrollment_id} updated",
        performed_by=enrollment["personId"],
    )

    updated_enrollment = db["enrollments"].find_one({"enrollmentId": enrollment_id})
    return updated_enrollment


@router.delete("/{enrollment_id}")
def delete_enrollment(enrollment_id: str, db: Database = Depends(get_db)):
    enrollment = db["enrollments"].find_one({"enrollmentId": enrollment_id})
    if not enrollment:
        raise HTTPException(status_code=404, detail="Enrollment not found")

    db["enrollments"].update_one(
        {"enrollmentId": enrollment_id},
        {"$set": {"enrollmentStatus": EnrollmentStatus.DELETED.value}},
    )

    log_event(
        db,
        event_type=AuditEventType.ENROLLMENT_DELETED,
        person_id=enrollment["personId"],
        action_details=f"Enrollment {enrollment_id} deleted",
        performed_by=enrollment["personId"],
    )

    return {"success": True, "message": "Enrollment deleted"}
