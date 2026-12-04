"""
Enrollment document structure — Section 7: Enrollment Data Requirements,
extended with capture-time image quality metadata (luminance, face angle,
shadow score) stored alongside the faceTemplate. These fields are additions
beyond the FRD's mandatory field list, kept for quality auditing purposes.

No ORM needed for Mongo; this module defines a factory function that builds
a dict matching the FRD field list, ready to insert into the
enrollments_collection.

faceTemplate is stored as a native array of floats (not a JSON string —
Mongo documents support nested arrays natively, unlike SQL columns).
"""
import uuid
from datetime import datetime, timezone
from typing import Optional

from app.models.enums import EnrollmentStatus


def new_enrollment_document(
    person_id: str,
    person_name: str,
    face_template: list[float],
    enrolled_by: str,
    organization_id: Optional[str] = None,
    status: EnrollmentStatus = EnrollmentStatus.PENDING,
    capture_metadata: Optional[dict] = None,
) -> dict:
    """Builds a new enrollment document. Insert this directly into Mongo."""
    now = datetime.now(timezone.utc)
    capture_metadata = capture_metadata or {}
    return {
        "enrollmentId": f"ENR{uuid.uuid4().hex[:8].upper()}",
        "personId": person_id,
        "personName": person_name,
        "organizationId": organization_id,  # optional per FRD Section 7
        "faceTemplate": face_template,
        "enrollmentStatus": status.value,
        "enrolledOn": now,
        "enrolledBy": enrolled_by,
        "lastUpdatedOn": now,
        # Capture-time quality factors — not in the FRD's original field list,
        # added to support enrollment quality auditing.
        "luminance": capture_metadata.get("luminance"),
        "faceAngleYaw": capture_metadata.get("faceAngleYaw"),
        "faceAngleRoll": capture_metadata.get("faceAngleRoll"),
        "shadowScore": capture_metadata.get("shadowScore"),
    }
