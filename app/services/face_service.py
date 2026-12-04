"""
Core face recognition logic — Section 5.1 Step 4 (Face Validation),
Section 8.1 Steps 3-5 (Capture, Comparison), Section 7 (faceTemplate).

New in this version:
- Face distance checks (too far / too close) for both enrollment and verification
- Screen/video replay spoof detection via texture + reflection analysis
- Auto-resize before detection to handle high-resolution webcam captures
"""
import base64
from io import BytesIO
from typing import Optional

import cv2
import face_recognition
import numpy as np
from PIL import Image

# Match threshold — lower distance = more similar.
MATCH_THRESHOLD = 0.6

# Minimum image dimension before rejecting as too small.
MIN_IMAGE_DIMENSION = 200

# After resize, a face bounding box smaller than this fraction of the image
# area is treated as "too far" — the face is too small for reliable detection.
MIN_FACE_AREA_RATIO = 0.04   # face must occupy at least 4% of the image

# A face bounding box larger than this fraction is "too close" — landmarks
# become unreliable when the face fills nearly the entire frame.
MAX_FACE_AREA_RATIO = 0.75   # face must not exceed 75% of the image

# Resize width cap — see resize_for_detection() for explanation.
MAX_DETECTION_WIDTH = 800

# Spoof detection thresholds
# These are intentionally conservative — the goal is to catch obvious
# screen/photo replays without falsely rejecting real faces. Webcam JPEG
# compression and typical indoor lighting both reduce texture variance
# significantly, so thresholds must account for this.
#
# Real faces via webcam: texture variance typically 40-150 (varies with
# lighting, skin tone, camera quality)
# Screens/printed photos: texture variance typically 5-30 (very uniform)
MIN_TEXTURE_VARIANCE = 25.0    # only flag genuinely flat/smooth surfaces
#
# Real faces: edge ratio typically 0.05-0.25
# Screens with pixel grid patterns: edge ratio typically 0.40+
MAX_SCREEN_EDGE_RATIO = 0.45   # only flag unusually high edge density


class FaceValidationError(Exception):
    """Raised when an image fails validation, carrying the FRD status reason."""
    def __init__(self, reason: str, message: str = ""):
        self.reason = reason
        self.message = message
        super().__init__(reason)


def decode_base64_image(image_b64: str) -> np.ndarray:
    """Convert a base64 string into an OpenCV-compatible numpy array (RGB)."""
    try:
        image_bytes = base64.b64decode(image_b64)
        pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
        return np.array(pil_image)
    except Exception:
        raise FaceValidationError("INVALID_IMAGE", "Image data is invalid or corrupted")


def resize_for_detection(image: np.ndarray) -> np.ndarray:
    """
    Downscales large images before face detection, preserving aspect ratio.
    Webcams often capture at 1080p+; at full resolution a normally-positioned
    face occupies a small fraction of the frame which dlib's HOG detector
    frequently misses. Shrinking to 800px width makes the face proportionally
    larger, significantly improving detection reliability.
    """
    height, width = image.shape[:2]
    if width <= MAX_DETECTION_WIDTH:
        return image
    scale = MAX_DETECTION_WIDTH / width
    new_width = MAX_DETECTION_WIDTH
    new_height = int(height * scale)
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def check_image_quality(image: np.ndarray) -> None:
    """
    Section 5.1 Step 4: basic quality/visibility checks before face detection.
    Checks minimum dimensions, blur (Laplacian variance), and contrast
    (pixel std dev — catches images defeated by webcam auto-sharpening).
    """
    height, width = image.shape[:2]
    if height < MIN_IMAGE_DIMENSION or width < MIN_IMAGE_DIMENSION:
        raise FaceValidationError("LOW_QUALITY_IMAGE", "Image resolution is too low")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Blur check via Laplacian variance.
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 50:
        raise FaceValidationError("LOW_QUALITY_IMAGE", "Image is too blurry")

    # Contrast check — catches dark/washed-out/uniform images.
    contrast = float(np.std(gray))
    if contrast < 15:
        raise FaceValidationError("LOW_QUALITY_IMAGE", "Image has insufficient contrast")


def check_face_distance(image: np.ndarray, face_location: tuple) -> None:
    """
    Checks whether the face is too far from or too close to the camera,
    based on the size of the detected face bounding box relative to the
    total image area. Also checks that the face is fully within the frame —
    if any edge of the bounding box touches or exceeds the image boundary,
    the face is partially out of frame (too close/cropped) even if the
    area ratio check would otherwise pass.
    """
    image_height, image_width = image.shape[:2]
    image_area = image_height * image_width

    top, right, bottom, left = face_location
    face_width = right - left
    face_height = bottom - top
    face_area = face_width * face_height
    face_ratio = face_area / image_area

    # Boundary check — a small margin (5px) accounts for dlib occasionally
    # placing the bounding box 1-2 pixels outside the true face edge.
    # If any side of the face box is within this margin of the image edge,
    # the face is being clipped and we reject it as too close/out of frame.
    BOUNDARY_MARGIN = 5
    face_touching_edge = (
        top <= BOUNDARY_MARGIN or
        left <= BOUNDARY_MARGIN or
        bottom >= image_height - BOUNDARY_MARGIN or
        right >= image_width - BOUNDARY_MARGIN
    )

    if face_touching_edge:
        raise FaceValidationError(
            "FACE_TOO_CLOSE",
            "Your face is partially out of frame — please move back until your entire face is visible"
        )

    if face_ratio < MIN_FACE_AREA_RATIO:
        raise FaceValidationError(
            "FACE_TOO_FAR",
            f"Please move closer to the camera (face occupies {face_ratio:.1%} of frame, minimum {MIN_FACE_AREA_RATIO:.0%})"
        )
    if face_ratio > MAX_FACE_AREA_RATIO:
        raise FaceValidationError(
            "FACE_TOO_CLOSE",
            f"Please move further from the camera (face occupies {face_ratio:.1%} of frame, maximum {MAX_FACE_AREA_RATIO:.0%})"
        )


def check_spoof(image: np.ndarray, face_location: tuple) -> None:
    """
    Multi-signal screen/video replay spoof detection.
    Requires 2+ signals to fail simultaneously to trigger SPOOF_DETECTED.
    Any internal error is caught and logged — spoof check failures never
    crash the server or block legitimate verification attempts.
    """
    import logging
    logger = logging.getLogger("spoof_detection")

    try:
        top, right, bottom, left = face_location
        face_region = image[top:bottom, left:right]
        if face_region.size == 0:
            return

        gray_face = cv2.cvtColor(face_region, cv2.COLOR_RGB2GRAY)
        failed_signals = []

        # Signal 1: texture variance.
        try:
            local_laplacian = cv2.Laplacian(gray_face, cv2.CV_64F)
            texture_variance = float(local_laplacian.var())
            logger.warning(f"[SPOOF] texture_variance={texture_variance:.2f} (min=25.0)")
            if texture_variance < MIN_TEXTURE_VARIANCE:
                failed_signals.append(f"texture_variance={texture_variance:.1f}")
        except Exception as e:
            logger.warning(f"[SPOOF] texture_variance check failed: {e}")

        # Signal 2: edge density ratio.
        try:
            edges = cv2.Canny(gray_face, threshold1=50, threshold2=150)
            edge_ratio = float(np.count_nonzero(edges)) / float(gray_face.size) if gray_face.size > 0 else 0.0
            logger.warning(f"[SPOOF] edge_ratio={edge_ratio:.4f} (max=0.45)")
            if edge_ratio > MAX_SCREEN_EDGE_RATIO:
                failed_signals.append(f"edge_ratio={edge_ratio:.3f}")
        except Exception as e:
            logger.warning(f"[SPOOF] edge_ratio check failed: {e}")

        # Signal 3: colour temperature (blue/red ratio).
        try:
            red_mean  = float(np.mean(face_region[:, :, 0]))
            blue_mean = float(np.mean(face_region[:, :, 2]))
            blue_red_ratio = blue_mean / (red_mean + 1e-6)
            logger.warning(f"[SPOOF] blue_red_ratio={blue_red_ratio:.4f} (max=1.25)")
            if blue_red_ratio > 1.25:
                failed_signals.append(f"blue_red_ratio={blue_red_ratio:.2f}")
        except Exception as e:
            logger.warning(f"[SPOOF] blue_red_ratio check failed: {e}")

        # Signal 4: FFT frequency ratio.
        try:
            fft = np.fft.fft2(gray_face)
            fft_shifted = np.fft.fftshift(fft)
            magnitude = np.abs(fft_shifted)
            h, w = magnitude.shape
            if h > 4 and w > 4:  # guard against tiny face regions
                magnitude[h//2-2:h//2+2, w//2-2:w//2+2] = 0
            freq_ratio = float(np.max(magnitude)) / (float(np.mean(magnitude)) + 1e-6)
            logger.warning(f"[SPOOF] freq_ratio={freq_ratio:.2f} (max=400)")
            if freq_ratio > 400:
                failed_signals.append(f"freq_ratio={freq_ratio:.1f}")
        except Exception as e:
            logger.warning(f"[SPOOF] freq_ratio check failed: {e}")

        logger.warning(f"[SPOOF] failed_signals={failed_signals} (need 2+ to reject)")

        if len(failed_signals) >= 2:
            raise FaceValidationError(
                "SPOOF_DETECTED",
                f"Multiple spoof signals triggered: {', '.join(failed_signals)}"
            )

    except FaceValidationError:
        raise  # re-raise spoof detection results normally
    except Exception as e:
        # Any unexpected error in spoof detection is logged but never
        # crashes the server or blocks a legitimate verification.
        logger.error(f"[SPOOF] Unexpected error in spoof detection: {e} — allowing through")


def detect_single_face(image: np.ndarray) -> tuple:
    """
    Section 5.1 Step 4: validates presence and single face detection.
    Returns the face location box if exactly one face is found.
    Uses number_of_times_to_upsample=1 for better angle/distance tolerance.

    Carries the same >10-faces sanity guard and sub-1% noise filter as
    liveness_service.py's process_frame(). This function is the single-shot
    detection path used by compare_faces() (including /public/verify) and
    generate_face_template() (enrollment) — a corrupted or empty frame here
    (e.g. camera not yet ready, JPEG artifact) can make dlib's HOG detector
    return hundreds of false-positive boxes, and running landmark detection
    on that many boxes is what caused the original faces_found=467 server
    crash. Without this guard, that failure mode is unprotected on every
    call site that isn't the liveness stream.
    """
    import logging
    logger = logging.getLogger("face_detection")

    height, width = image.shape[:2]
    image_area = height * width

    face_locations = face_recognition.face_locations(
        image, number_of_times_to_upsample=1
    )

    if len(face_locations) > 10:
        logger.warning(
            f"[FACE_DETECT] faces_found={len(face_locations)} — "
            f"suspiciously high, treating as NO_FACE_FOUND"
        )
        raise FaceValidationError("NO_FACE_FOUND", "No face detected in the image")

    # Filter out noise artifacts — bounding boxes under 1% of image area are
    # almost never real faces, just detection noise from a corrupted or
    # low-quality frame.
    MIN_FACE_AREA_RATIO_DETECT = 0.01
    face_locations = [
        loc for loc in face_locations
        if ((loc[1] - loc[3]) * (loc[2] - loc[0])) / image_area >= MIN_FACE_AREA_RATIO_DETECT
    ]

    if len(face_locations) == 0:
        raise FaceValidationError("NO_FACE_FOUND", "No face detected in the image")
    if len(face_locations) > 1:
        raise FaceValidationError("MULTIPLE_FACES", "Multiple faces detected — only one person should be in frame")

    return face_locations[0]


def measure_luminance(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return round(float(np.mean(gray)), 2)


def measure_face_angle(image: np.ndarray, face_location: tuple) -> dict:
    landmarks_list = face_recognition.face_landmarks(image, face_locations=[face_location])
    if not landmarks_list:
        return {"yaw": 0.0, "roll": 0.0}

    landmarks = landmarks_list[0]
    left_eye = landmarks.get("left_eye")
    right_eye = landmarks.get("right_eye")
    nose_bridge = landmarks.get("nose_bridge")

    if not left_eye or not right_eye:
        return {"yaw": 0.0, "roll": 0.0}

    left_eye_center = np.mean(left_eye, axis=0)
    right_eye_center = np.mean(right_eye, axis=0)

    dy = right_eye_center[1] - left_eye_center[1]
    dx = right_eye_center[0] - left_eye_center[0]
    roll_degrees = float(np.degrees(np.arctan2(dy, dx)))

    yaw_degrees = 0.0
    if nose_bridge:
        nose_point = np.array(nose_bridge[0])
        eye_midpoint_x = (left_eye_center[0] + right_eye_center[0]) / 2.0
        eye_distance = np.linalg.norm(right_eye_center - left_eye_center)
        if eye_distance > 0:
            offset_ratio = (nose_point[0] - eye_midpoint_x) / eye_distance
            yaw_degrees = float(offset_ratio * 90)

    return {"yaw": round(yaw_degrees, 2), "roll": round(roll_degrees, 2)}


def measure_shadow_presence(image: np.ndarray, face_location: tuple) -> float:
    top, right, bottom, left = face_location
    face_region = image[top:bottom, left:right]
    if face_region.size == 0:
        return 0.0

    gray_face = cv2.cvtColor(face_region, cv2.COLOR_RGB2GRAY)
    mid = gray_face.shape[1] // 2
    left_half = gray_face[:, :mid]
    right_half = gray_face[:, mid:]

    if left_half.size == 0 or right_half.size == 0:
        return 0.0

    left_mean = float(np.mean(left_half))
    right_mean = float(np.mean(right_half))
    shadow_score = abs(left_mean - right_mean) / 255.0
    return round(min(shadow_score, 1.0), 4)


def extract_capture_metadata(image: np.ndarray, face_location: tuple) -> dict:
    angle = measure_face_angle(image, face_location)
    return {
        "luminance": measure_luminance(image),
        "faceAngleYaw": angle["yaw"],
        "faceAngleRoll": angle["roll"],
        "shadowScore": measure_shadow_presence(image, face_location),
    }


def run_full_face_validation(image: np.ndarray, check_spoofing: bool = True) -> tuple:
    """
    Complete validation pipeline shared between enrollment and verification:
    1. Quality check (blur, contrast, dimensions)
    2. Face detection (exactly one face)
    3. Distance check (not too far, not too close)
    4. Spoof detection (not a screen/photo replay)

    Returns (image, face_location) ready for embedding generation.
    check_spoofing can be set False for liveness frames (where we check
    spoof at the final verification step instead, not per-frame).
    """
    check_image_quality(image)
    face_location = detect_single_face(image)
    check_face_distance(image, face_location)
    if check_spoofing:
        check_spoof(image, face_location)
    return image, face_location


def generate_face_template(image_b64: str) -> tuple[list[float], dict]:
    """
    Full enrollment-side pipeline: decode -> resize -> validate -> embed.
    Returns (faceTemplate, captureMetadata).
    """
    image = decode_base64_image(image_b64)
    image = resize_for_detection(image)
    image, face_location = run_full_face_validation(image, check_spoofing=True)

    encodings = face_recognition.face_encodings(image, known_face_locations=[face_location])
    if not encodings:
        raise FaceValidationError("NO_FACE_FOUND", "Could not generate face embedding")

    embedding = encodings[0]
    metadata = extract_capture_metadata(image, face_location)
    return embedding.tolist(), metadata


def compare_faces(face_template: list[float], captured_image_b64: str) -> tuple[float, bool]:
    """
    Section 8.1 Step 5: Face Comparison.
    Returns (confidence_score, is_match).
    """
    stored_embedding = np.array(face_template)

    image = decode_base64_image(captured_image_b64)
    image = resize_for_detection(image)
    image, face_location = run_full_face_validation(image, check_spoofing=True)

    encodings = face_recognition.face_encodings(image, known_face_locations=[face_location])
    if not encodings:
        raise FaceValidationError("NO_FACE_FOUND", "Could not generate face embedding")

    captured_embedding = encodings[0]
    distance = face_recognition.face_distance([stored_embedding], captured_embedding)[0]
    confidence_score = max(0.0, 1.0 - distance)
    is_match = distance <= MATCH_THRESHOLD

    return round(float(confidence_score), 4), bool(is_match)


if __name__ == "__main__":
    import sys

    def image_file_to_b64(path: str) -> str:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    if len(sys.argv) != 3:
        print("Usage: python -m app.services.face_service <enroll_image.jpg> <verify_image.jpg>")
        sys.exit(1)

    enroll_img_b64 = image_file_to_b64(sys.argv[1])
    verify_img_b64 = image_file_to_b64(sys.argv[2])

    print("Generating face template from enrollment image...")
    template, metadata = generate_face_template(enroll_img_b64)
    print(f"Template generated (128-dim embedding). Metadata: {metadata}")

    print("Comparing against verification image...")
    score, matched = compare_faces(template, verify_img_b64)
    print(f"Confidence score: {score} | Match: {matched}")
