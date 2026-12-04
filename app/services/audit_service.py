"""
Audit logging service — Section 15. Called from enrollment/verification
routes whenever an auditable event occurs.
"""
from pymongo.database import Database

from app.models.audit import new_audit_document
from app.models.enums import AuditEventType


def log_event(
    db: Database,
    event_type: AuditEventType,
    person_id: str,
    action_details: str,
    performed_by: str,
) -> dict:
    entry = new_audit_document(
        event_type=event_type,
        person_id=person_id,
        action_details=action_details,
        performed_by=performed_by,
    )
    db["audit_logs"].insert_one(entry)
    return entry
