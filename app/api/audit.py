"""
Audit retrieval endpoints — Section 16: Retrieve Enrollment Audit, Retrieve Verification Audit.
"""
from fastapi import APIRouter, Depends
from pymongo.database import Database

from app.db.session import get_db
from app.models.enums import AuditEventType

router = APIRouter(prefix="/audit", tags=["Audit"])

ENROLLMENT_EVENTS = [
    AuditEventType.ENROLLMENT_CREATED.value,
    AuditEventType.ENROLLMENT_UPDATED.value,
    AuditEventType.ENROLLMENT_DISABLED.value,
    AuditEventType.ENROLLMENT_DELETED.value,
]

VERIFICATION_EVENTS = [
    AuditEventType.VERIFICATION_ATTEMPTED.value,
    AuditEventType.VERIFICATION_SUCCESSFUL.value,
    AuditEventType.VERIFICATION_FAILED.value,
    AuditEventType.VERIFICATION_REJECTED.value,
]


def _strip_mongo_id(doc: dict) -> dict:
    """
    Mongo's auto-generated _id field is an ObjectId, which FastAPI's default
    JSON encoder cannot serialize. Since every document already has its own
    application-level ID field (auditId), the Mongo _id is just dropped here
    rather than converted, since nothing in this API needs it.
    """
    doc.pop("_id", None)
    return doc


@router.get("/all")
def get_all_audit_logs(db: Database = Depends(get_db)):
    """
    Returns every audit log entry across all people, most recent first.
    Used by the audit viewer page to show a full activity timeline without
    needing to look up one personId at a time.
    """
    logs = list(db["audit_logs"].find().sort("timestamp", -1))
    return [_strip_mongo_id(log) for log in logs]


@router.get("/enrollment/{person_id}")
def get_enrollment_audit(person_id: str, db: Database = Depends(get_db)):
    logs = list(
        db["audit_logs"]
        .find({"personId": person_id, "eventType": {"$in": ENROLLMENT_EVENTS}})
        .sort("timestamp", -1)
    )
    return [_strip_mongo_id(log) for log in logs]


@router.get("/verification/{person_id}")
def get_verification_audit(person_id: str, db: Database = Depends(get_db)):
    logs = list(
        db["audit_logs"]
        .find({"personId": person_id, "eventType": {"$in": VERIFICATION_EVENTS}})
        .sort("timestamp", -1)
    )
    return [_strip_mongo_id(log) for log in logs]
