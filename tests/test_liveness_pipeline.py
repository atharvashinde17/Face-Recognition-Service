"""End-to-end liveness tests on real images through dlib (detection, landmarks, EAR, blinks)."""
import time

from app.models.enums import LivenessStatus
from app.services.liveness_service import LivenessSession, eye_aspect_ratio
from tests.helpers import blink_sequence, close_eyes, load_photo

import face_recognition


def timestamps(n, fps=12, start_ms=1000.0):
    return [start_ms + i * 1000.0 / fps for i in range(n)]


def ear_of(frame):
    lm = face_recognition.face_landmarks(frame)[0]
    return (eye_aspect_ratio(lm["left_eye"]) + eye_aspect_ratio(lm["right_eye"])) / 2


def test_painted_eyelids_read_as_closed_eyes():
    frame = load_photo()
    assert ear_of(close_eyes(frame)) < 0.75 * ear_of(frame)


def test_two_blinks_in_one_batch_pass():
    frames = blink_sequence("ooooocccoooooocccoo")
    session = LivenessSession()
    assert session.process_frames(frames, timestamps(len(frames))) == LivenessStatus.PASSED
    assert session.blink_count == 2


def test_blinks_split_across_batches_pass():
    frames = blink_sequence("ooooooooccccoooooooooccccooo", seed=1)
    times = timestamps(len(frames))
    session = LivenessSession()
    statuses = [session.process_frames(frames[i:i + 5], times[i:i + 5]) for i in range(0, len(frames), 5)]
    assert statuses[-1] == LivenessStatus.PASSED, statuses
    assert session.blink_count == 2


def test_open_eyes_only_never_pass():
    frames = blink_sequence("o" * 48, seed=2, max_shift=3)
    session = LivenessSession()
    status = session.process_frames(frames, timestamps(len(frames)))
    assert status == LivenessStatus.IN_PROGRESS
    assert session.blink_count == 0


def test_works_without_client_timestamps():
    frames = blink_sequence("ooooocccoooooocccoo", seed=3)
    session = LivenessSession()
    assert session.process_frames(frames) == LivenessStatus.PASSED


def test_blank_frame_reports_face_not_found():
    import numpy as np
    session = LivenessSession()
    assert session.process_frames([np.zeros((360, 480, 3), np.uint8)]) == LivenessStatus.FACE_NOT_FOUND


def test_timeout_after_time_limit(monkeypatch):
    import app.services.liveness_service as ls
    session = LivenessSession()
    session.process_frames(blink_sequence("ooo"), timestamps(3))
    real_time = time.time
    monkeypatch.setattr(ls.time, "time", lambda: real_time() + ls.MAX_LIVENESS_SECONDS + 1)
    assert session.process_frames(blink_sequence("ooo", seed=4)) == LivenessStatus.TIMEOUT


def test_batch_is_fast_enough_for_real_time():
    """12 frames (1 s of video) must be analysed well within 1 s on a normal CPU."""
    frames = blink_sequence("o" * 12, seed=5)
    session = LivenessSession()
    session.process_frames(frames[:2], timestamps(2))  # warm-up
    t = time.perf_counter()
    session.process_frames(frames, timestamps(12, start_ms=5000))
    assert time.perf_counter() - t < 0.6
