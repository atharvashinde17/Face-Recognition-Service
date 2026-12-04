"""
Two-blink liveness detection — Section 9.
Now includes per-frame distance checks (too far/too close) and
spoof detection (screen/video replay), returning specific status
codes so the frontend can show actionable messages.
"""
import time
import logging
from dataclasses import dataclass, field
from typing import List

import cv2
import face_recognition
import numpy as np
from scipy.spatial import distance as dist

from app.models.enums import LivenessStatus
from app.services.face_service import (
    resize_for_detection,
    check_face_distance,
    check_spoof,
    FaceValidationError,
)

logger = logging.getLogger("liveness")

EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 1
MAX_LIVENESS_SECONDS = 8  # increased from 5 to account for heavier spoof detection per frame


def eye_aspect_ratio(eye_points: List[tuple]) -> float:
    """Standard EAR formula from 6 eye landmark points."""
    p2_p6 = dist.euclidean(eye_points[1], eye_points[5])
    p3_p5 = dist.euclidean(eye_points[2], eye_points[4])
    p1_p4 = dist.euclidean(eye_points[0], eye_points[3])
    return (p2_p6 + p3_p5) / (2.0 * p1_p4)


def enhance_for_detection(image: np.ndarray) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to the
    luminance channel only, boosting local contrast in dim/backlit frames
    without distorting colour. dlib's HOG face detector is disproportionately
    sensitive to contrast, not just raw face size — in dim or backlit
    lighting, a face that's already smaller due to distance can drop below
    the detector's reliable threshold even though it's still a normal,
    reasonable working distance.

    This is a detection-only enhancement. It is used exclusively for
    face_locations()/face_landmarks() calls below — never passed to
    check_spoof(), which relies on genuine, unmodified texture variance and
    would be corrupted by artificial contrast boosting, and never stored.

    Note: this compensates for a known accuracy limitation of the current
    dlib/HOG detector in poor lighting — it does not eliminate it. If
    lighting stays genuinely dim, the InsightFace/ArcFace upgrade already
    identified as the next accuracy improvement (see handoff doc) is the
    real fix, since it's substantially more robust to lighting and distance
    variance than dlib's HOG detector.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)


@dataclass
class LivenessSession:
    start_time: float = field(default_factory=time.time)
    blink_count: int = 0
    consecutive_low_ear_frames: int = 0
    status: LivenessStatus = LivenessStatus.PENDING
    frame_count: int = 0  # tracks total frames processed

    # Debounce for FACE_TOO_FAR / FACE_TOO_CLOSE — see process_frame().
    # dlib's bounding box can jitter slightly frame-to-frame near a distance
    # threshold, which previously caused the reported status to flicker
    # between IN_PROGRESS and a distance warning every other frame. Requiring
    # the same distance verdict on 2 consecutive frames before surfacing it
    # smooths this out at the cost of ~300ms extra latency on a genuine
    # distance issue — an acceptable trade for a stable message.
    _last_distance_issue: str = ""
    _distance_issue_streak: int = 0

    # Run full spoof check every N frames rather than every frame.
    # FFT and colour analysis are expensive — running them on every 150ms
    # frame causes the server to fall behind, eating into the 5-second
    # liveness window. Every 5th frame still catches spoofs reliably since
    # a video call or photo doesn't change between frames.
    SPOOF_CHECK_INTERVAL: int = 5

    def process_frame(self, frame: np.ndarray) -> LivenessStatus:
        """Feed one frame at a time; returns the current liveness status."""
        elapsed = time.time() - self.start_time
        if elapsed > MAX_LIVENESS_SECONDS:
            self.status = LivenessStatus.TIMEOUT
            return self.status

        self.status = LivenessStatus.IN_PROGRESS
        self.frame_count += 1

        frame = resize_for_detection(frame)
        height, width = frame.shape[:2]
        image_area = height * width

        # Minimum-dimension floor — face_service.py's check_image_quality()
        # rejects anything under MIN_IMAGE_DIMENSION (200px) before it ever
        # reaches dlib, but this liveness path never had that check. Feeding
        # dlib's HOG detector a frame smaller than its detection window is a
        # known trigger for a native-level crash (no Python exception, no
        # traceback — the process just dies), which matches crashes that
        # show no faces_found= log line at all. resize_for_detection() only
        # ever shrinks, so a malformed/near-empty decoded frame (e.g. camera
        # not fully ready, corrupted canvas capture) passes straight through
        # to dlib unguarded without this check.
        MIN_LIVENESS_FRAME_DIMENSION = 200
        if height < MIN_LIVENESS_FRAME_DIMENSION or width < MIN_LIVENESS_FRAME_DIMENSION:
            logger.warning(
                f"[LIVENESS] frame={self.frame_count} "
                f"size={width}x{height} — below minimum dimension, "
                f"treating as FACE_NOT_FOUND instead of calling dlib"
            )
            self.status = LivenessStatus.FACE_NOT_FOUND
            return self.status

        # Enhance contrast for detection only (see enhance_for_detection
        # docstring) — dlib's detector is sensitive to contrast, not just
        # face size, and this compensates somewhat for dim/backlit lighting
        # combined with a smaller (but not truly extreme) distance. The
        # original `frame` is preserved unmodified for check_spoof() and
        # check_face_distance() below.
        detection_frame = enhance_for_detection(frame)

        # Step 1: detect faces with upsampling for better angle tolerance.
        face_locations = face_recognition.face_locations(
            detection_frame, number_of_times_to_upsample=1
        )

        # Sanity check — more than 10 detected "faces" almost certainly means
        # corrupted image data or a dlib detection failure, not real faces.
        # In this case treat it as no face found rather than crashing on 467
        # face locations.
        if len(face_locations) > 10:
            logger.warning(
                f"[LIVENESS] frame={self.frame_count} "
                f"size={width}x{height} "
                f"faces_found={len(face_locations)} — suspiciously high, treating as FACE_NOT_FOUND"
            )
            self.status = LivenessStatus.FACE_NOT_FOUND
            return self.status

        # Filter out noise artifacts — a bounding box this small is almost
        # certainly not a real face, just detection noise from compressed or
        # low-quality frames.
        #
        # This was previously 0.01 (1%), which sat ABOVE the "too far"
        # classification threshold used later in check_face_distance()
        # (MIN_FACE_AREA_RATIO = 0.04, i.e. 4%). That meant a legitimately
        # detected but distant face — anywhere under 1% of the frame — was
        # being discarded here as "noise" before check_face_distance() ever
        # got a chance to correctly classify it as FACE_TOO_FAR. The result
        # was FACE_NOT_FOUND shown to the user instead of an actionable
        # "move closer" message. True noise artifacts (compression blocks,
        # spurious HOG false positives) are typically an order of magnitude
        # smaller than any real, distant face, so 0.0015 (0.15%) still
        # filters genuine junk while letting real small detections through
        # to be classified properly.
        MIN_FACE_AREA_RATIO_LIVENESS = 0.0015
        face_locations = [
            loc for loc in face_locations
            if ((loc[1] - loc[3]) * (loc[2] - loc[0])) / image_area >= MIN_FACE_AREA_RATIO_LIVENESS
        ]

        # Fallback to upsample=2 if nothing left after filtering.
        if not face_locations:
            face_locations = face_recognition.face_locations(
                detection_frame, number_of_times_to_upsample=2
            )
            # Apply same sanity check and filter to fallback results.
            if len(face_locations) > 10:
                face_locations = []
            else:
                face_locations = [
                    loc for loc in face_locations
                    if ((loc[1] - loc[3]) * (loc[2] - loc[0])) / image_area >= MIN_FACE_AREA_RATIO_LIVENESS
                ]

        logger.warning(
            f"[LIVENESS] frame={self.frame_count} "
            f"size={width}x{height} "
            f"faces_found={len(face_locations)}"
        )

        if not face_locations:
            self.status = LivenessStatus.FACE_NOT_FOUND
            return self.status

        face_location = face_locations[0]

        # Step 2: distance check — runs every frame since it's lightweight.
        DISTANCE_DEBOUNCE_FRAMES = 2
        try:
            check_face_distance(frame, face_location)
            # Passed cleanly — reset any pending distance-issue streak.
            self._last_distance_issue = ""
            self._distance_issue_streak = 0
        except FaceValidationError as e:
            if e.reason in ("FACE_TOO_FAR", "FACE_TOO_CLOSE"):
                if self._last_distance_issue == e.reason:
                    self._distance_issue_streak += 1
                else:
                    self._last_distance_issue = e.reason
                    self._distance_issue_streak = 1

                if self._distance_issue_streak >= DISTANCE_DEBOUNCE_FRAMES:
                    self.status = (
                        LivenessStatus.FACE_TOO_FAR if e.reason == "FACE_TOO_FAR"
                        else LivenessStatus.FACE_TOO_CLOSE
                    )
                else:
                    # Only one frame has flagged this so far — don't disrupt
                    # the UI with a flickery message yet, wait for confirmation.
                    self.status = LivenessStatus.IN_PROGRESS
            return self.status

        # Step 3: spoof check — runs every Nth frame only.
        # FFT and multi-signal analysis is too slow to run every 150ms frame.
        # Every 5th frame (~once per 750ms) is sufficient to catch a static
        # screen/video replay without blocking the blink detection pipeline.
        if self.frame_count % self.SPOOF_CHECK_INTERVAL == 0:
            try:
                check_spoof(frame, face_location)
            except FaceValidationError:
                self.status = LivenessStatus.SPOOF_DETECTED
                return self.status

        # Step 4: get landmarks and compute EAR for blink detection.
        # Uses detection_frame (not the original) since face_location's
        # coordinates were computed against it — staying consistent avoids
        # subtle landmark misalignment from mixing enhanced/original pixels.
        face_landmarks_list = face_recognition.face_landmarks(
            detection_frame, face_locations=[face_location]
        )
        if not face_landmarks_list:
            self.status = LivenessStatus.FACE_NOT_FOUND
            return self.status

        landmarks = face_landmarks_list[0]
        left_eye = landmarks.get("left_eye")
        right_eye = landmarks.get("right_eye")
        if not left_eye or not right_eye:
            self.status = LivenessStatus.FACE_NOT_FOUND
            return self.status

        avg_ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

        if avg_ear < EAR_THRESHOLD:
            self.consecutive_low_ear_frames += 1
        else:
            if self.consecutive_low_ear_frames >= EAR_CONSEC_FRAMES:
                self.blink_count += 1
            self.consecutive_low_ear_frames = 0

        if self.blink_count >= 2:
            self.status = LivenessStatus.PASSED

        return self.status

    def finalize(self) -> LivenessStatus:
        if self.status not in (LivenessStatus.PASSED, LivenessStatus.TIMEOUT, LivenessStatus.SPOOF_DETECTED):
            self.status = LivenessStatus.FAILED
        return self.status
