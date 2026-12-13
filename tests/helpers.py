"""Test helpers: builds webcam-like frame sequences with real blinks from a still photo.

A closed eye is simulated by painting skin colour over each eye (found with dlib's landmarks) and
drawing a dark lash line, which the landmark model reads as a closed eyelid. The test photo is the
project author's own webcam snapshot.
"""
import base64
import io
import os

import cv2
import face_recognition
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHOTO = os.path.join(ROOT, "test_photo_1.jpg")


def load_photo(width: int = 640) -> np.ndarray:
    image = Image.open(PHOTO).convert("RGB")
    image.thumbnail((width, width))
    return np.array(image)


def close_eyes(frame: np.ndarray) -> np.ndarray:
    box = face_recognition.face_locations(frame, number_of_times_to_upsample=1)[0]
    landmarks = face_recognition.face_landmarks(frame, [box])[0]
    out = frame.astype(float)
    for key in ("left_eye", "right_eye"):
        pts = np.array(landmarks[key])
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        w, h = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        # Skin colour: median of a patch just below the eye.
        skin = np.median(frame[y1 + int(h * 1.2):y1 + int(h * 2.2), x0:x1].reshape(-1, 3), axis=0)
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(w / 2 + 5), int(h / 2 + 4)), 0, 0, 360, 255, -1)
        alpha = (cv2.GaussianBlur(mask, (5, 5), 0) / 255.0)[..., None]
        out = out * (1 - alpha) + skin * alpha
        lash_y = int(cy + 1)
        out = out.astype(np.uint8)
        cv2.line(out, (int(x0 - 1), lash_y), (int(x1 + 1), lash_y), (35, 25, 25), 4, cv2.LINE_AA)
        out = out.astype(float)
    return out.astype(np.uint8)


def jitter(frame: np.ndarray, rng: np.random.Generator, max_shift: int = 3) -> np.ndarray:
    """Small head movement plus sensor noise, so consecutive frames are never identical."""
    dx, dy = rng.integers(-max_shift, max_shift + 1, size=2)
    moved = np.roll(np.roll(frame, int(dy), axis=0), int(dx), axis=1)
    noise = rng.normal(0, 2.0, frame.shape)
    return np.clip(moved.astype(float) + noise, 0, 255).astype(np.uint8)


def blink_sequence(pattern: str, seed: int = 0, width: int = 640, max_shift: int = 1) -> list:
    """Frames for a pattern such as "oooooccooooocco" (o = eyes open, c = eyes closed).

    The painted eyelid is read reliably as closed only while the face box stays put, so blink
    sequences use +-1 px of head movement; open-eye-only sequences can use more (max_shift=3).
    """
    rng = np.random.default_rng(seed)
    open_frame = load_photo(width)
    closed_frame = close_eyes(open_frame)
    return [jitter(closed_frame if ch == "c" else open_frame, rng, max_shift) for ch in pattern]


def to_b64(frame: np.ndarray, quality: int = 80) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()
