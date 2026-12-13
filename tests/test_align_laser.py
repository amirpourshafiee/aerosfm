"""The laser must be lined up with the photos before it can judge anything."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import align_laser  # noqa: E402
import lidar_pose_check  # noqa: E402

WIDTH, HEIGHT = 1200, 900
K = np.array([[1000.0, 0, 600], [0, 1000.0, 450], [0, 0, 1.0]])


def _town(seed, offset=(0.0, 0.0)):
    """A photo of roofs over ground, and a laser cloud of the same town that
    sits `offset` metres to one side of where the camera was."""
    rng = np.random.default_rng(seed)
    gray = np.full((HEIGHT, WIDTH), 70, np.uint8)
    roofs = []                                     # in picture pixels
    for col in range(5):
        for row in range(4):
            x, y = 90 + 210 * col + rng.integers(0, 40), 90 + 190 * row + rng.integers(0, 40)
            w, h = rng.integers(70, 130), rng.integers(60, 110)
            roofs.append((x, y, x + w, y + h))
            gray[y:y + h, x:x + w] = 190
    gray = np.clip(gray + rng.normal(0, 6, gray.shape), 0, 255).astype(np.uint8)
    pix = rng.uniform([0, 0], [WIDTH, HEIGHT], (30000, 2))
    z = np.full(len(pix), 80.0)
    for x0, y0, x1, y1 in roofs:
        on = (pix[:, 0] >= x0) & (pix[:, 0] < x1) & (pix[:, 1] >= y0) & (pix[:, 1] < y1)
        z[on] = 72.0
    X = np.c_[(pix - K[:2, 2]) / K[0, 0] * z[:, None], z]
    return gray, X - np.array([offset[0], offset[1], 0.0])


def test_fit_recovers_a_known_shift():
    offset = (0.6, -0.35)                          # 8 and 4.5 pixels
    pairs, gradients = [], []
    for seed in range(4):
        gray, cloud = _town(seed, offset)
        pairs.append(align_laser.jump_pairs(cloud, K, WIDTH, HEIGHT))
        gradients.append(align_laser.image_gradient(gray))
    shift, score = align_laser.fit_shift(pairs, gradients, K)
    np.testing.assert_allclose(shift[:2], offset, atol=0.1)
    assert shift[2] == 0.0
    assert score > 1.2 * align_laser.alignment_score((0, 0, 0), pairs, gradients, K)


def test_correction_moves_points_sideways_and_keeps_their_depth():
    _, cloud = _town(0, (0.6, -0.35))
    _, truth = _town(0)
    fixed = align_laser.to_camera(cloud, np.eye(3), np.zeros(3), (0.6, -0.35, 0.0))
    np.testing.assert_allclose(fixed, truth, atol=1e-9)
    np.testing.assert_array_equal(fixed[:, 2], cloud[:, 2])


def test_only_agreeing_modest_fits_are_used():
    agree = [[0.50, -0.30, 0.0], [0.58, -0.40, 0.0]]
    assert align_laser.trustworthy(np.array([0.54, -0.35, 0.0]), agree)
    assert not align_laser.trustworthy(np.array([0.1, -0.3, 0.0]),
                                       [[0.1, -0.3, 0.0], [-0.6, 0.2, 0.0]])
    assert not align_laser.trustworthy(np.array([-3.9, 0.2, 0.0]),
                                       [[-3.9, 0.2, 0.0], [-3.85, 0.2, 0.0]])


def test_shift_file_is_optional(tmp_path):
    assert tuple(align_laser.read_shift(tmp_path)) == (0.0, 0.0, 0.0)
    (tmp_path / align_laser.FILE).write_text('{"shift_m": [0.1, -0.2, 0.0]}')
    assert align_laser.read_shift(tmp_path) == [0.1, -0.2, 0.0]


def test_every_scanner_calibration_has_its_camera_matrix():
    assert set(lidar_pose_check.CAMERA) == set(lidar_pose_check.CALIBRATION)
    K_town = lidar_pose_check.camera_matrix_for("AMtown01")
    assert K_town[0, 0] == pytest.approx(1453.72) and K_town[1, 2] == pytest.approx(1041.78)
    with pytest.raises(ValueError):
        lidar_pose_check.camera_matrix_for("Elsewhere01")
