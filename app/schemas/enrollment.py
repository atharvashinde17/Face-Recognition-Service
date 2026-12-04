"""
Request/response schemas — shapes match Section 21 sample structures exactly.
"""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator

from app.models.enums import EnrollmentStatus


def _validate_numeric_org_id(value: Optional[str]) -> Optional[str]:
    """organizationId must contain digits only, if provided."""
    if value is not None and not value.isdigit():
        raise ValueError("organizationId must contain numeric characters only")
    return value


class CreateEnrollmentRequest(BaseModel):
    personId: str
    personName: str
    organizationId: Optional[str] = None
    image: str  # base64-encoded image string

    @field_validator("organizationId")
    @classmethod
    def organization_id_numeric(cls, value):
        return _validate_numeric_org_id(value)


class CreateEnrollmentResponse(BaseModel):
    success: bool
    enrollmentId: str
    status: EnrollmentStatus
    message: str


class EnrollmentStatusResponse(BaseModel):
    personId: str
    enrollmentId: str
    status: EnrollmentStatus


class UpdateEnrollmentRequest(BaseModel):
    personName: Optional[str] = None
    organizationId: Optional[str] = None
    image: Optional[str] = None  # allow re-capturing the face

    @field_validator("organizationId")
    @classmethod
    def organization_id_numeric(cls, value):
        return _validate_numeric_org_id(value)


class EnrollmentRecord(BaseModel):
    enrollmentId: str
    personId: str
    personName: str
    organizationId: Optional[str] = None
    enrollmentStatus: EnrollmentStatus
    enrolledOn: datetime
    enrolledBy: str
    lastUpdatedOn: datetime
    faceTemplate: Optional[list[float]] = None  # exposed here for the demo viewer page;
    # in a production-facing API this would typically be omitted from responses.
    luminance: Optional[float] = None
    faceAngleYaw: Optional[float] = None
    faceAngleRoll: Optional[float] = None
    shadowScore: Optional[float] = None

    class Config:
        from_attributes = True
