"""
Liveness endpoints (Section 9).

POST /liveness/start   opens a session.
POST /liveness/frame   sends webcam frames to it, either one frame ("image") or, preferably, a
                       short batch of consecutive frames ("images" plus capture "timestamps").

Sessions live in this process's memory, so the service runs as a single worker. A session expires
10 minutes after it was opened; a PASSED session can be used by one verification, within 2 minutes.
"""
import threading
import time
import uuid
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.models.enums import LivenessStatus
from app.services.face_service import FaceValidationError, decode_base64_image
from app.services.liveness_service import (
    BLINKS_REQUIRED,
    MAX_FRAMES_PER_REQUEST,
    MAX_LIVENESS_SECONDS,
    LivenessSession,
)

router = APIRouter(prefix="/liveness", tags=["Liveness"])

SESSION_TTL_SECONDS = 600
PASSED_TTL_SECONDS = 120

_active_sessions: dict[str, LivenessSession] = {}
# Session id -> time it passed. Written the moment a frame batch reaches PASSED, so a verification
# request sent immediately afterwards always sees the result.
_passed_sessions: dict[str, float] = {}
_registry_lock = threading.Lock()


class StartLivenessResponse(BaseModel):
    sessionId: str
    status: LivenessStatus
    instruction: str
    blinksRequired: int = BLINKS_REQUIRED
    timeLimitSeconds: float = MAX_LIVENESS_SECONDS


class LivenessFrameRequest(BaseModel):
    sessionId: str
    image: Optional[str] = Field(None, description="One base64 JPEG/PNG frame")
    images: Optional[List[str]] = Field(
        None, max_length=MAX_FRAMES_PER_REQUEST,
        description="Consecutive base64 frames, oldest first (recommended: ~12 fps capture)")
    timestamps: Optional[List[float]] = Field(
        None, max_length=MAX_FRAMES_PER_REQUEST,
        description="Capture time of each frame in milliseconds, e.g. performance.now()")

    @model_validator(mode="after")
    def _one_source(self):
        if not self.image and not self.images:
            raise ValueError("Send 'image' or 'images'")
        return self


class LivenessFrameResponse(BaseModel):
    sessionId: str
    status: LivenessStatus
    blinkCount: int
    blinksRequired: int = BLINKS_REQUIRED
    framesProcessed: int = 0
    eyeOpenness: Optional[float] = None  # latest EAR / personal open-eye EAR (1.0 = open)
    message: str = ""


MESSAGES = {
    LivenessStatus.PENDING: "Waiting...",
    LivenessStatus.PASSED: "Liveness check passed.",
    LivenessStatus.FAILED: "Liveness check failed. Please try again.",
    LivenessStatus.FACE_NOT_FOUND: "Face not detected — look at the camera, with your face in the centre of the frame.",
    LivenessStatus.TIMEOUT: "Time limit exceeded. Please try again.",
    LivenessStatus.FACE_TOO_FAR: "You are too far from the camera — please move closer.",
    LivenessStatus.FACE_TOO_CLOSE: "You are too close to the camera — please move back.",
    LivenessStatus.SPOOF_DETECTED: "Possible screen or photo replay detected. Please use a live camera.",
}


def _purge_expired(now: float) -> None:
    for sid, session in list(_active_sessions.items()):
        if now - session.created_at > SESSION_TTL_SECONDS:
            _active_sessions.pop(sid, None)
    for sid, passed_at in list(_passed_sessions.items()):
        if now - passed_at > PASSED_TTL_SECONDS:
            _passed_sessions.pop(sid, None)


@router.post("/start", response_model=StartLivenessResponse)
def start_liveness_session():
    now = time.time()
    session_id = uuid.uuid4().hex[:16]
    with _registry_lock:
        _purge_expired(now)
        _active_sessions[session_id] = LivenessSession(created_at=now)
    return StartLivenessResponse(
        sessionId=session_id,
        status=LivenessStatus.PENDING,
        instruction="Look at the camera and blink twice.",
    )


@router.post("/frame", response_model=LivenessFrameResponse)
def submit_liveness_frame(payload: LivenessFrameRequest):
    with _registry_lock:
        session = _active_sessions.get(payload.sessionId)
    if not session or time.time() - session.created_at > SESSION_TTL_SECONDS:
        raise HTTPException(status_code=404, detail="Liveness session not found or expired")

    encoded = payload.images or [payload.image]
    timestamps = payload.timestamps if payload.images else None
    frames, kept_times = [], []
    for i, item in enumerate(encoded):
        try:
            frames.append(decode_base64_image(item))
            if timestamps and len(timestamps) == len(encoded):
                kept_times.append(timestamps[i])
        except FaceValidationError:
            continue  # skip an unreadable frame, keep the rest of the batch

    with session.lock:
        if not frames:
            status = session.status if session.is_finished else LivenessStatus.FACE_NOT_FOUND
            message = "Could not read the camera frames."
        else:
            status = session.process_frames(frames, kept_times if len(kept_times) == len(frames) else None)
            message = MESSAGES.get(
                status, f"Blink twice ({session.blink_count}/{BLINKS_REQUIRED} detected)")
        if status == LivenessStatus.PASSED:
            with _registry_lock:
                _passed_sessions.setdefault(payload.sessionId, time.time())

        return LivenessFrameResponse(
            sessionId=payload.sessionId,
            status=status,
            blinkCount=session.blink_count,
            framesProcessed=session.frame_count,
            eyeOpenness=session.detector.openness,
            message=message,
        )


def get_session_status(session_id: str) -> LivenessStatus:
    now = time.time()
    with _registry_lock:
        passed_at = _passed_sessions.get(session_id)
        if passed_at is not None and now - passed_at <= PASSED_TTL_SECONDS:
            return LivenessStatus.PASSED
        session = _active_sessions.get(session_id)
    if not session:
        return LivenessStatus.FAILED
    return LivenessStatus.FAILED if session.status == LivenessStatus.PASSED else session.status


def clear_session(session_id: str) -> None:
    """Called by the verification endpoints: a liveness result can be used only once."""
    with _registry_lock:
        _active_sessions.pop(session_id, None)
        _passed_sessions.pop(session_id, None)
