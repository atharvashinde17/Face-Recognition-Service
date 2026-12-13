"""
Two-blink liveness detection (Section 9).

How it works
------------
The browser films the person at about 12 frames per second and sends the frames to the server in
small batches. For every frame the server finds the eyes with dlib's 68-point landmark model and
computes the eye aspect ratio (EAR): eye height divided by eye width. EAR drops sharply for the
100-400 ms that the eyelids are closed during a blink.

Two design decisions make this reliable:

1. Enough frames. A blink is shorter than the time the server needs to run face detection on a slow
   CPU, so analysing one frame per request (the first version) saw roughly one frame per second and
   missed most blinks. Now face *detection* (slow, ~90 ms on a laptop and several times that on a
   free cloud instance) runs once per batch on a half-size frame, and the face box is reused for the
   following frames (detected again if the face moves). The landmark step is fast (~1-3 ms), so
   every captured frame is analysed. The face crop is enlarged before landmarks are found, because
   dlib rounds landmarks to whole pixels and an open eye is only 4-6 px tall in a webcam frame.

2. A personal threshold. A fixed "EAR below 0.25 means closed" rule fails for many people: eye shape,
   glasses, camera angle and smiling all change the open-eye EAR (a smiling test photo sits at 0.21
   with the eyes open, so the old rule saw permanently closed eyes and never counted a blink).
   BlinkDetector instead learns each person's open-eye EAR during the session and counts a blink
   when EAR falls well below that personal baseline and comes back up within a blink-like time.

Each frame also gets the distance check (too far / too close) and, at most every 0.7 s, the
screen/photo replay check from face_service.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import cv2
import face_recognition
import numpy as np

from app.models.enums import LivenessStatus
from app.services.face_service import (
    FaceValidationError,
    check_face_distance,
    check_spoof,
    resize_for_detection,
)

logger = logging.getLogger("liveness")

# --- Session rules -----------------------------------------------------------------------------
BLINKS_REQUIRED = 2
# Time limit, counted from the first frame the server receives. The FRD asks for 5 seconds; the
# default is longer because the public demo runs on a slow free server and visitors first read the
# instruction. Set LIVENESS_TIMEOUT_SECONDS=5 for strict FRD behaviour.
MAX_LIVENESS_SECONDS = float(os.environ.get("LIVENESS_TIMEOUT_SECONDS", "15"))
MAX_FRAMES_PER_REQUEST = 20
MIN_LIVENESS_FRAME_DIMENSION = 200  # smaller frames are rejected before they reach dlib

# --- Blink rules (see BlinkDetector) -----------------------------------------------------------
CLOSE_RATIO = 0.80       # eyes are "closing" when EAR < 80% of the person's open-eye EAR
CLOSED_RATIO = 0.72      # a blink must reach below 72% (a real blink goes to ~30-50%)
REOPEN_RATIO = 0.88      # ... and the eyes are "open again" when EAR is back above 88% of it
MAX_BLINK_SECONDS = 0.8  # a closure longer than this is not a blink (eyes shut, looking down)
MIN_BLINK_GAP_SECONDS = 0.12
MAX_FRAME_GAP_SECONDS = 0.6  # a longer gap while the eyes are closed means we lost the blink
BASELINE_WINDOW = 24     # open-eye EAR samples kept (about 2 s at 12 fps)
BASELINE_PERCENTILE = 50  # median: open-eye frames sit at 0.87-1.07 of it in testing
MIN_BASELINE_SAMPLES = 3

# --- Face finding ------------------------------------------------------------------------------
LANDMARK_FACE_WIDTH = 300        # face crops are enlarged to about this width for landmarks
REDETECT_DRIFT = 0.12            # re-detect when the face moved more than 12% of its width
NOISE_FACE_AREA_RATIO = 0.0015   # boxes smaller than this share of the frame are detector noise
MAX_PLAUSIBLE_FACES = 10         # more "faces" than this means a corrupted frame
SPOOF_CHECK_INTERVAL_SECONDS = 0.7
SPOOF_CONFIRMATIONS = 2          # consecutive failed replay checks before SPOOF_DETECTED
DISTANCE_DEBOUNCE_FRAMES = 2


def eye_aspect_ratio(eye_points: Sequence[tuple]) -> float:
    """EAR from the 6 landmark points of one eye (Soukupova and Cech, 2016).

    Points run p1..p6 around the eye: p1 and p4 are the corners, p2/p3 the upper lid, p6/p5 the
    lower lid. EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|).
    """
    p = np.asarray(eye_points, dtype=float)
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])
    if horizontal <= 1e-6:
        return 0.0
    return float(vertical / (2.0 * horizontal))


def enhance_for_detection(image: np.ndarray) -> np.ndarray:
    """CLAHE on the luminance channel: lifts local contrast in dim or backlit frames.

    dlib's HOG detector is sensitive to contrast. This copy is used only for finding the face; the
    landmark step and the replay check see the original pixels (CLAHE amplifies sensor noise, which
    made the eye measurement noisier in testing).
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class BlinkDetector:
    """Counts blinks in a stream of (EAR, time) samples using a personal open-eye baseline.

    State machine:
      OPEN   -> CLOSED  when EAR < baseline * CLOSE_RATIO
      CLOSED -> OPEN    when EAR > baseline * REOPEN_RATIO; counted as a blink if the closure
                        lasted at most MAX_BLINK_SECONDS and went below baseline * CLOSED_RATIO
                        (so a single noisy frame that dips a little is not a blink)
    The baseline is the median of recent open-state EAR values, so it follows the person
    (and slow changes such as a smile or a head tilt) but ignores the blinks themselves. If the eyes
    stay "closed" much longer than a blink, the closure is abandoned and the baseline restarts from
    the current level, so a lasting change of posture cannot lock the detector in the closed state.
    """

    def __init__(self) -> None:
        self.history: deque[float] = deque(maxlen=BASELINE_WINDOW)
        self.blinks = 0
        self.last_ear: Optional[float] = None
        self._last_t: Optional[float] = None
        self._closed_since: Optional[float] = None
        self._closed_samples: List[float] = []
        self._last_blink_t = float("-inf")

    @property
    def baseline(self) -> Optional[float]:
        if len(self.history) < MIN_BASELINE_SAMPLES:
            return None
        return float(np.percentile(self.history, BASELINE_PERCENTILE))

    @property
    def openness(self) -> Optional[float]:
        """Latest EAR as a share of the open-eye baseline (1.0 = normal open eyes)."""
        base = self.baseline
        if base is None or self.last_ear is None or base <= 0:
            return None
        return round(min(self.last_ear / base, 1.5), 3)

    def reset_closure(self) -> None:
        self._closed_since = None
        self._closed_samples = []

    def update(self, ear: float, t: float) -> bool:
        """Feed one sample; returns True when this sample completes a blink."""
        self.last_ear = ear
        gap = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t

        if self._closed_since is not None and gap > MAX_FRAME_GAP_SECONDS:
            self.reset_closure()  # frames went missing in the middle of a closure: can't judge it

        base = self.baseline
        if base is None:
            self.history.append(ear)
            return False

        if self._closed_since is None:
            if ear < base * CLOSE_RATIO and t - self._last_blink_t >= MIN_BLINK_GAP_SECONDS:
                self._closed_since = t
                self._closed_samples = [ear]
            else:
                self.history.append(ear)
            return False

        # Eyes are currently closed.
        if ear >= base * REOPEN_RATIO:
            duration = t - self._closed_since
            deep_enough = min(self._closed_samples) <= base * CLOSED_RATIO
            self.reset_closure()
            self.history.append(ear)
            if duration <= MAX_BLINK_SECONDS and deep_enough:
                self.blinks += 1
                self._last_blink_t = t
                return True
            return False

        self._closed_samples.append(ear)
        if t - self._closed_since > 2 * MAX_BLINK_SECONDS:
            # Not a blink: a lasting change (eyes shut, looking down, new lighting). Restart the
            # baseline from the current level instead of waiting forever for the eyes to
            # "reopen"; it re-learns within a few frames if the eyes do open again.
            self.history.clear()
            self.history.extend(self._closed_samples[-6:])
            self.reset_closure()
        return False


@dataclass
class FrameResult:
    status: LivenessStatus
    ear: Optional[float] = None


@dataclass
class LivenessSession:
    created_at: float = field(default_factory=time.time)
    first_frame_at: Optional[float] = None
    status: LivenessStatus = LivenessStatus.PENDING
    frame_count: int = 0
    detector: BlinkDetector = field(default_factory=BlinkDetector)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # Face tracking between detections: the last detector box and the landmark centre it belongs to.
    _box: Optional[tuple] = None
    _box_centre: Optional[np.ndarray] = None
    _last_spoof_check: float = float("-inf")
    _spoof_strikes: int = 0
    _last_distance_issue: str = ""
    _distance_issue_streak: int = 0
    _last_client_t: Optional[float] = None
    _last_server_t: Optional[float] = None

    @property
    def blink_count(self) -> int:
        return self.detector.blinks

    @property
    def is_finished(self) -> bool:
        return self.status in (LivenessStatus.PASSED, LivenessStatus.TIMEOUT,
                               LivenessStatus.SPOOF_DETECTED, LivenessStatus.FAILED)

    # ------------------------------------------------------------------ public API
    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> LivenessStatus:
        """Feed a single frame (kept for API clients that send one frame per request)."""
        return self.process_frames([frame], None if timestamp is None else [timestamp])

    def process_frames(self, frames: Sequence[np.ndarray],
                       timestamps_ms: Optional[Sequence[float]] = None) -> LivenessStatus:
        """Feed a batch of consecutive frames (oldest first).

        timestamps_ms are the client's capture times in milliseconds (any origin). They are only
        used to measure how long a blink lasted; the overall time limit uses the server clock.
        """
        if self.is_finished:
            return self.status

        now = time.time()
        if self.first_frame_at is None:
            self.first_frame_at = now
        if now - self.first_frame_at > MAX_LIVENESS_SECONDS:
            self.status = LivenessStatus.TIMEOUT
            return self.status

        times = self._frame_times(len(frames), timestamps_ms, now)
        self._box = None  # re-detect at the start of every batch; track within it
        last = LivenessStatus.IN_PROGRESS

        for frame, t in zip(frames, times):
            self.frame_count += 1
            result = self._analyse(frame, t)
            last = result.status
            if self.detector.blinks >= BLINKS_REQUIRED:
                self.status = LivenessStatus.PASSED
                return self.status
            if result.status == LivenessStatus.SPOOF_DETECTED:
                self.status = result.status
                return self.status

        self.status = last
        return self.status

    def finalize(self) -> LivenessStatus:
        if self.status not in (LivenessStatus.PASSED, LivenessStatus.TIMEOUT,
                               LivenessStatus.SPOOF_DETECTED):
            self.status = LivenessStatus.FAILED
        return self.status

    # ------------------------------------------------------------------ internals
    def _frame_times(self, n: int, timestamps_ms: Optional[Sequence[float]], now: float) -> List[float]:
        """Seconds on a per-session time axis for each frame in the batch.

        Client timestamps are used when they are present, increasing and plausible (no faster than
        60 fps on average and not running ahead of the server clock). Otherwise the frames are
        spread evenly between the previous batch and now.
        """
        ok = (
            timestamps_ms is not None
            and len(timestamps_ms) == n
            and all(b > a for a, b in zip(timestamps_ms, timestamps_ms[1:]))
        )
        if ok:
            ts = [float(x) / 1000.0 for x in timestamps_ms]
            if self._last_client_t is not None:
                ok = ts[0] > self._last_client_t
                span_client = ts[-1] - self._last_client_t
                span_server = now - (self._last_server_t or now)
                ok = ok and span_client <= span_server + 2.0
            ok = ok and (n < 2 or (ts[-1] - ts[0]) >= (n - 1) / 60.0)
        if ok:
            self._last_client_t = ts[-1]
            self._last_server_t = now
            return ts

        # Fallback: even spacing on the server clock.
        start = self._last_server_t if self._last_server_t is not None else now - n / 12.0
        step = max((now - start) / max(n, 1), 1e-3)
        self._last_server_t = now
        self._last_client_t = None
        return [start + step * (i + 1) for i in range(n)]

    def _detect(self, frame: np.ndarray) -> Optional[tuple]:
        """Find the largest plausible face. Tries a half-size copy first (4x cheaper)."""
        height, width = frame.shape[:2]
        area = height * width
        enhanced = enhance_for_detection(frame)

        def plausible(locs, scale):
            if len(locs) > MAX_PLAUSIBLE_FACES:
                return []
            boxes = [tuple(int(round(v / scale)) for v in loc) for loc in locs]
            return [b for b in boxes if (b[1] - b[3]) * (b[2] - b[0]) / area >= NOISE_FACE_AREA_RATIO]

        boxes: list = []
        if width >= 400:
            small = cv2.resize(enhanced, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
            boxes = plausible(face_recognition.face_locations(small, number_of_times_to_upsample=1), 0.5)
        if not boxes:
            boxes = plausible(face_recognition.face_locations(enhanced, number_of_times_to_upsample=1), 1.0)
        if not boxes:
            return None
        return max(boxes, key=lambda b: (b[1] - b[3]) * (b[2] - b[0]))

    @staticmethod
    def _landmarks(frame: np.ndarray, box: tuple) -> Optional[dict]:
        """68-point landmarks for one face box, with sub-pixel precision.

        dlib returns whole-pixel landmark positions. At webcam resolution an open eye is only
        4-6 px tall, so one pixel of rounding moves EAR by 20% or more, as much as a blink. The
        face crop is therefore enlarged (to ~LANDMARK_FACE_WIDTH px wide) and contrast-enhanced
        before the landmark model runs, and the points are scaled back as floats.
        """
        height, width = frame.shape[:2]
        top, right, bottom, left = box
        face_w = max(right - left, 1)
        m = int(0.25 * max(bottom - top, face_w))
        y0, x0 = max(0, top - m), max(0, left - m)
        y1, x1 = min(height, bottom + m), min(width, right + m)
        if y1 - y0 < 20 or x1 - x0 < 20:
            return None
        k = min(max(1.0, LANDMARK_FACE_WIDTH / face_w), 4.0)
        crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
        if k > 1.0:
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        # No CLAHE here: local contrast boosting amplifies sensor noise and doubled the EAR noise
        # in testing. A dark face only gets a global brightness stretch.
        lo, hi = np.percentile(crop, (1, 99))
        if hi - lo > 10 and crop.mean() < 80:
            crop = np.clip((crop.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        local = tuple(int(round(v * k)) for v in (top - y0, right - x0, bottom - y0, left - x0))
        found = face_recognition.face_landmarks(crop, face_locations=[local])
        if not found:
            return None
        return {name: [(x / k + x0, y / k + y0) for (x, y) in pts] for name, pts in found[0].items()}

    def _distance_status(self, frame: np.ndarray, box: tuple) -> Optional[LivenessStatus]:
        try:
            check_face_distance(frame, box)
        except FaceValidationError as e:
            if e.reason not in ("FACE_TOO_FAR", "FACE_TOO_CLOSE"):
                raise
            if self._last_distance_issue == e.reason:
                self._distance_issue_streak += 1
            else:
                self._last_distance_issue, self._distance_issue_streak = e.reason, 1
            if self._distance_issue_streak >= DISTANCE_DEBOUNCE_FRAMES:
                return LivenessStatus[e.reason]
            return None
        self._last_distance_issue, self._distance_issue_streak = "", 0
        return None

    def _analyse(self, frame: np.ndarray, t: float) -> FrameResult:
        frame = resize_for_detection(frame)
        height, width = frame.shape[:2]
        if height < MIN_LIVENESS_FRAME_DIMENSION or width < MIN_LIVENESS_FRAME_DIMENSION:
            # Tiny or broken frames can crash dlib's detector natively; never pass them on.
            self._box = None
            return FrameResult(LivenessStatus.FACE_NOT_FOUND)

        if self._box is None:
            box = self._detect(frame)
            if box is None:
                self._box_centre = None
                return FrameResult(LivenessStatus.FACE_NOT_FOUND)
            self._box, self._box_centre = box, None
        box = self._box

        landmarks = self._landmarks(frame, box)
        left_eye = landmarks.get("left_eye") if landmarks else None
        right_eye = landmarks.get("right_eye") if landmarks else None
        if not left_eye or not right_eye:
            self._box = None
            return FrameResult(LivenessStatus.FACE_NOT_FOUND)

        # Keep using this box for the following frames (the landmark model tolerates small head
        # movements, and a fixed box gives steadier landmarks than one that follows every frame's
        # noise). If the face has drifted noticeably from where it was detected, detect again.
        centre = np.mean(np.array(landmarks["chin"] + landmarks["nose_bridge"], dtype=float), axis=0)
        if self._box_centre is None:
            self._box_centre = centre
        elif np.linalg.norm(centre - self._box_centre) > REDETECT_DRIFT * (box[1] - box[3]):
            self._box = None

        distance = self._distance_status(frame, box)
        if distance is not None:
            return FrameResult(distance)

        if t - self._last_spoof_check >= SPOOF_CHECK_INTERVAL_SECONDS:
            self._last_spoof_check = t
            try:
                check_spoof(frame, box)
                self._spoof_strikes = 0
            except FaceValidationError:
                self._spoof_strikes += 1
                if self._spoof_strikes >= SPOOF_CONFIRMATIONS:
                    return FrameResult(LivenessStatus.SPOOF_DETECTED)

        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        if self.detector.update(ear, t):
            logger.info("[LIVENESS] blink %d at frame %d (EAR %.3f, baseline %.3f)",
                        self.detector.blinks, self.frame_count, ear, self.detector.baseline or 0)
        return FrameResult(LivenessStatus.IN_PROGRESS, ear)
