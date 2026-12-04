"""
Status enums kept in one place so the API, DB, and services
all reference the exact same FRD-defined values.
"""
import enum


class EnrollmentStatus(str, enum.Enum):
    ENROLLED = "ENROLLED"
    PENDING = "PENDING"
    DISABLED = "DISABLED"
    DELETED = "DELETED"
    FAILED = "FAILED"


class VerificationStatus(str, enum.Enum):
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    NOT_ENROLLED = "NOT_ENROLLED"
    NO_FACE_FOUND = "NO_FACE_FOUND"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    LOW_QUALITY_IMAGE = "LOW_QUALITY_IMAGE"
    INVALID_IMAGE = "INVALID_IMAGE"
    LIVENESS_FAILED = "LIVENESS_FAILED"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    # Distance-based statuses — added to handle too-far/too-close cases
    # for both enrollment and verification.
    FACE_TOO_FAR = "FACE_TOO_FAR"
    FACE_TOO_CLOSE = "FACE_TOO_CLOSE"
    # Spoof detection
    SPOOF_DETECTED = "SPOOF_DETECTED"


class LivenessStatus(str, enum.Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    PASSED = "PASSED"
    FAILED = "FAILED"
    FACE_NOT_FOUND = "FACE_NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    # Distance-based statuses for liveness frames
    FACE_TOO_FAR = "FACE_TOO_FAR"
    FACE_TOO_CLOSE = "FACE_TOO_CLOSE"
    # Spoof detection
    SPOOF_DETECTED = "SPOOF_DETECTED"


class AuditEventType(str, enum.Enum):
    # Section 15.1 - Enrollment Audit Events
    ENROLLMENT_CREATED = "ENROLLMENT_CREATED"
    ENROLLMENT_UPDATED = "ENROLLMENT_UPDATED"
    ENROLLMENT_DISABLED = "ENROLLMENT_DISABLED"
    ENROLLMENT_DELETED = "ENROLLMENT_DELETED"
    # Section 15.2 - Verification Audit Events
    VERIFICATION_ATTEMPTED = "VERIFICATION_ATTEMPTED"
    VERIFICATION_SUCCESSFUL = "VERIFICATION_SUCCESSFUL"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    VERIFICATION_REJECTED = "VERIFICATION_REJECTED"
