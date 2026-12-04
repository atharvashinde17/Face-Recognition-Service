"""
Verification document structure — Section 12: Verification Data Requirements.
enrollmentId is stored as a plain reference string (Mongo has no foreign keys —
this is the manual-reference pattern mentioned in the tech stack doc).
"""
import uuid
from datetime import datetime, timezone
from typing import Optional

from app.models.enums import VerificationStatus


def new_verification_document(
    enrollment_id: str,
    person_id: str,
    status: VerificationStatus,
    confidence_score: float,
    failure_reason: Optional[str] = None,
    device_information: Optional[str] = None,
    location_information: Optional[str] = None,
) -> dict:
    """Builds a new verification document. Insert this directly into Mongo."""
    return {
        "verificationId": f"VER{uuid.uuid4().hex[:8].upper()}",
        "enrollmentId": enrollment_id,  # manual reference, not a Mongo foreign key
        "personId": person_id,
        "verificationStatus": status.value,
        "confidenceScore": confidence_score,
        "failureReason": failure_reason,  # optional per FRD Section 12
        "verificationTimestamp": datetime.now(timezone.utc),
        "deviceInformation": device_information,    # optional per FRD Section 12
        "locationInformation": location_information,  # optional per FRD Section 12
    }
