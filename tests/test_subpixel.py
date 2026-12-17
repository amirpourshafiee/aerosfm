import cv2
import numpy as np
import pytest

from ziggurat_sfm import subpixel, synthetic


def _warped_pair(seed, angle_deg, scale, shift=(12.3, -7.6), gain=1.0, bias=0.0):
    """A textured image, its warp, and the exact 2x3 map between them in
    COLMAP pixel coordinates."""
    rng = np.random.default_rng(seed)
    ref = cv2.GaussianBlur(synthetic._texture(rng, 512), (0, 0), 1.0)
    a = np.deg2rad(angle_deg)
    A = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.array([256.0, 256.0])
    t = c + shift - A @ c
    # warpAffine works on pixel indices, i.e. COLMAP coordinates minus 0.5.
    M = np.c_[A, A @ [0.5, 0.5] + t - 0.5]
    tgt = cv2.warpAffine(ref, M, (512, 512), flags=cv2.INTER_CUBIC)
    tgt = np.clip(tgt.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    return ref, tgt, A, t


@pytest.mark.parametrize("angle, scale, gain, bias", [
    (0, 1.0, 1.0, 0), (180, 1.0, 1.0, 0), (25, 1.15, 1.0, 0), (0, 1.0, 0.7, 30),
])
def test_alignment_recovers_the_true_position(angle, scale, gain, bias):
    ref, tgt, A, t = _warped_pair(1, angle, scale, gain=gain, bias=bias)
    rng = np.random.default_rng(2)
    p = rng.uniform(150, 360, (200, 2))
    truth = p @ A.T + t
    noisy = truth + rng.normal(0, 0.8, truth.shape)
    shift, score = subpixel.align_patches([ref, tgt], np.zeros(200), np.ones(200), p, noisy,
                                          np.tile(A.ravel(), (200, 1)))
    ok = score > 0.8
    assert ok.mean() > 0.8
    error = np.linalg.norm((noisy + shift - truth)[ok], axis=1)
    assert np.median(error) < 0.15
    assert np.median(error) < 0.2 * np.median(np.linalg.norm((noisy - truth)[ok], axis=1))


def test_flat_and_out_of_frame_patches_are_refused():
    flat = np.full((100, 100), 128, np.uint8)
    identity = [[1.0, 0, 0, 1.0]]
    _, score = subpixel.align_patches([flat, flat], [0], [1], [[50, 50]], [[50, 50]], identity)
    assert score[0] == -1
    ref, tgt, _, _ = _warped_pair(1, 0, 1.0)
    _, score = subpixel.align_patches([ref, tgt], [0], [1], [[3, 3]], [[3, 3]], identity)
    assert score[0] == -1
