"""
Liveness Detection endpoints — Section 9.
Now returns FACE_TOO_FAR, FACE_TOO_CLOSE, and SPOOF_DETECTED status codes
in addition to the original set, so the frontend can show specific,
actionable messages to the user.
"""
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.models.enums import LivenessStatus
from app.services.liveness_service import LivenessSession
from app.services.face_service import decode_base64_image, FaceValidationError

router = APIRouter(prefix="/liveness", tags=["Liveness"])

_active_sessions: dict[str, LivenessSession] = {}

# Separate set of session IDs that have definitively PASSED.
# This is updated the moment a frame returns PASSED status, before the
# verification request can arrive. Prevents a race condition where the
# automatic flow sends the verification request so quickly after the
# PASSED frame response that get_session_status() hasn't settled yet.
_passed_sessions: set[str] = set()


class StartLivenessResponse(BaseModel):
    sessionId: str
    status: LivenessStatus
    instruction: str


class LivenessFrameRequest(BaseModel):
    sessionId: str
    image: str


class LivenessFrameResponse(BaseModel):
    sessionId: str
    status: LivenessStatus
    blinkCount: int
    message: str = ""  # human-readable message for the frontend to display


@router.post("/start", response_model=StartLivenessResponse)
def start_liveness_session():
    session_id = uuid.uuid4().hex[:12]
    _active_sessions[session_id] = LivenessSession()
    return StartLivenessResponse(
        sessionId=session_id,
        status=LivenessStatus.PENDING,
        instruction="Please position your face in the frame and blink twice.",
    )


@router.post("/frame", response_model=LivenessFrameResponse)
def submit_liveness_frame(payload: LivenessFrameRequest):
    session = _active_sessions.get(payload.sessionId)
    if not session:
        raise HTTPException(status_code=404, detail="Liveness session not found or expired")

    try:
        image = decode_base64_image(payload.image)
    except FaceValidationError:
        return LivenessFrameResponse(
            sessionId=payload.sessionId,
            status=LivenessStatus.FACE_NOT_FOUND,
            blinkCount=session.blink_count,
            message="Could not read image frame.",
        )

    status = session.process_frame(image)

    # Mark as passed immediately in the dedicated set so get_session_status()
    # can reliably detect it even when the verification request arrives
    # within milliseconds of this frame response.
    if status == LivenessStatus.PASSED:
        _passed_sessions.add(payload.sessionId)

    # Map each status to a helpful message the frontend displays to the user.
    messages = {
        LivenessStatus.PENDING: "Waiting...",
        LivenessStatus.IN_PROGRESS: f"Please blink twice... ({session.blink_count}/2 detected)",
        LivenessStatus.PASSED: "Liveness check passed.",
        LivenessStatus.FAILED: "Liveness check failed. Please try again.",
        LivenessStatus.FACE_NOT_FOUND: "Face not detected — position your face in the centre of the frame.",
        LivenessStatus.TIMEOUT: "Time limit exceeded. Please try again.",
        LivenessStatus.FACE_TOO_FAR: "You are too far from the camera — please move closer.",
        LivenessStatus.FACE_TOO_CLOSE: "You are too close to the camera — please move back.",
        LivenessStatus.SPOOF_DETECTED: "Possible screen or photo replay detected. Please use a live camera.",
    }

    return LivenessFrameResponse(
        sessionId=payload.sessionId,
        status=status,
        blinkCount=session.blink_count,
        message=messages.get(status, ""),
    )


def get_session_status(session_id: str) -> LivenessStatus:
    # Check the passed set first — this is set the moment PASSED is detected,
    # before any verification request can arrive, so it's the most reliable
    # source of truth in the automatic flow.
    if session_id in _passed_sessions:
        return LivenessStatus.PASSED
    session = _active_sessions.get(session_id)
    if not session:
        return LivenessStatus.FAILED
    return session.status


def clear_session(session_id: str):
    _active_sessions.pop(session_id, None)
    _passed_sessions.discard(session_id)
