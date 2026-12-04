"""
Verification request/response schemas — shapes match Section 21 samples exactly.
"""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel

from app.models.enums import VerificationStatus


class VerifyFaceRequest(BaseModel):
    personId: Optional[str] = None
    enrollmentId: Optional[str] = None  # Section 8.1 Step 2: accept either identifier
    sessionId: Optional[str] = None  # liveness session from POST /liveness/start;
    # if omitted, liveness is skipped (useful for quick testing, but not FRD-compliant)
    image: str  # base64-encoded image string


class VerifyFaceResponse(BaseModel):
    verificationId: str
    status: VerificationStatus
    confidenceScore: float
    failureReason: Optional[str] = None
    timestamp: datetime


class VerificationRecord(BaseModel):
    verificationId: str
    enrollmentId: str
    personId: str
    verificationStatus: VerificationStatus
    confidenceScore: float
    failureReason: Optional[str] = None
    verificationTimestamp: datetime
    deviceInformation: Optional[str] = None
    locationInformation: Optional[str] = None

    class Config:
        from_attributes = True
