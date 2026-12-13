"""Unit tests for the blink state machine, using synthetic eye-aspect-ratio (EAR) signals."""
import numpy as np

from app.services.liveness_service import BlinkDetector

FPS = 12


def run(detector, ears, fps=FPS, t0=0.0):
    hits = []
    for i, ear in enumerate(ears):
        if detector.update(ear, t0 + i / fps):
            hits.append(i)
    return hits


def signal(open_ear, pattern, noise=0.006, closed_ratio=0.45, seed=0):
    """'o' = open frame, 'c' = closed frame, 'h' = half-closed frame."""
    rng = np.random.default_rng(seed)
    level = {"o": 1.0, "c": closed_ratio, "h": 0.74}
    return [open_ear * level[ch] + rng.normal(0, noise) for ch in pattern]


def test_counts_two_normal_blinks():
    d = BlinkDetector()
    hits = run(d, signal(0.30, "oooooooooocccooooooooooccoooooo"))
    assert d.blinks == 2 and len(hits) == 2


def test_low_open_eye_ratio_still_works():
    """Regression: with the old fixed 0.25 threshold, a person whose open-eye EAR is 0.21
    (smiling, narrow eyes, glasses) looked permanently closed and could never pass."""
    d = BlinkDetector()
    run(d, signal(0.21, "oooooooooocooooooooocooooo", closed_ratio=0.6))
    assert d.blinks == 2


def test_shallow_dip_is_not_a_blink():
    """One frame at 74% of normal (landmark noise, a squint) is not a closed eye."""
    d = BlinkDetector()
    run(d, signal(0.30, "oooooooooohooooooooohoooo"))
    assert d.blinks == 0


def test_single_frame_blink_at_low_frame_rate():
    d = BlinkDetector()
    run(d, signal(0.28, "oooooochooooooohcoooo"), fps=8)
    assert d.blinks == 2


def test_noise_alone_is_not_a_blink():
    d = BlinkDetector()
    run(d, signal(0.30, "o" * 240, noise=0.012, seed=3))  # 20 s of open eyes with 4% noise
    assert d.blinks == 0


def test_slow_change_such_as_a_smile_is_not_a_blink():
    d = BlinkDetector()
    ears = list(np.linspace(0.30, 0.24, 36)) + [0.24] * 24  # 20% drop over 3 s, then steady
    run(d, ears)
    assert d.blinks == 0


def test_eyes_held_shut_is_not_a_blink_and_detector_recovers():
    d = BlinkDetector()
    ears = signal(0.30, "o" * 12 + "c" * 36 + "o" * 12)  # eyes closed for 3 s
    run(d, ears)
    assert d.blinks == 0
    run(d, signal(0.30, "ooooccoooooccooo", seed=5), t0=10.0)
    assert d.blinks == 2


def test_lasting_posture_change_does_not_lock_the_detector():
    """Looking down lowers EAR for good; after a moment the baseline adapts and blinks count again."""
    d = BlinkDetector()
    run(d, signal(0.30, "o" * 24))
    run(d, signal(0.21, "o" * 60, seed=1), t0=2.0)          # new posture, 5 s
    run(d, signal(0.21, "oooocccoooooccooo", seed=2), t0=7.0)
    assert d.blinks == 2


def test_frame_gap_during_closure_is_ignored():
    d = BlinkDetector()
    run(d, signal(0.30, "oooooooo"))
    d.update(0.12, 1.0)   # eyes close...
    d.update(0.30, 2.5)   # ...and the next frame arrives 1.5 s later: not measurable as a blink
    assert d.blinks == 0


def test_openness_reports_share_of_baseline():
    d = BlinkDetector()
    run(d, [0.30] * 10)
    assert abs(d.openness - 1.0) < 1e-6
    d.update(0.15, 1.0)
    assert abs(d.openness - 0.5) < 1e-6
