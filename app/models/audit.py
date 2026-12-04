"""
Audit log document structure — Section 15.3: Audit Record Fields.
"""
import uuid
from datetime import datetime, timezone

from app.models.enums import AuditEventType


def new_audit_document(
    event_type: AuditEventType,
    person_id: str,
    action_details: str,
    performed_by: str,
) -> dict:
    """Builds a new audit log document. Insert this directly into Mongo."""
    return {
        "auditId": f"AUD{uuid.uuid4().hex[:8].upper()}",
        "eventType": event_type.value,
        "personId": person_id,
        "timestamp": datetime.now(timezone.utc),
        "actionDetails": action_details,
        "performedBy": performed_by,
    }
