"""The LiDAR comparison must itself be right before its numbers mean anything."""
import pathlib
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import eval_dense  # noqa: E402
from align_laser import to_camera  # noqa: E402
from lidar_pose_check import calibration_for  # noqa: E402

K = np.array([[560.0, 0, 320], [0, 560.0, 240], [0, 0, 1.0]])


def _pinhole():
    cam = types.SimpleNamespace(width=640, height=480)
    cam.cam_from_img = lambda p: (np.asarray(p) - K[:2, 2]) / K[0, 0]
    return cam


def test_lidar_forward_axis_becomes_camera_depth():
    view = {"K": K, "gray": np.zeros((480, 640))}
    points = np.array([[80.0, 0.0, 0.0],      # straight ahead of the scanner
                       [-80.0, 0.0, 0.0],     # behind it
                       [10.0, 90.0, 0.0]])    # far outside the picture
    R, t = calibration_for("AMtown01")
    u, v, z = eval_dense.lidar_in_view(to_camera(points, R, t), K, _pinhole(), view)
    assert len(z) == 1
    assert z[0] == pytest.approx(80.0, abs=0.1)
    assert abs(u[0] - 320) < 8 and abs(v[0] - 240) < 8


def test_depth_errors_separate_scale_offset_from_noise():
    truth = np.linspace(60, 100, 101)
    ours = truth * 1.02
    ours[:10] = 0                             # nothing reconstructed there
    row = eval_dense.depth_errors([(ours, truth)])
    assert row["completeness"] == pytest.approx(91 / 101)
    assert row["depth_bias"] == pytest.approx(0.02)
    assert row["median_abs_error_m_bias_removed"] == pytest.approx(0, abs=1e-9)
    assert row["within_1pct_bias_removed"] == 1.0


def test_depth_errors_with_nothing_to_compare():
    row = eval_dense.depth_errors([(np.zeros(5), np.full(5, 80.0))])
    assert row == {"completeness": 0.0, "compared": 0}
