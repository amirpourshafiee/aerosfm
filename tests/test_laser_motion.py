"""The laser shift model: velocity in camera frame and the timing fit."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import laser_motion as lm  # noqa: E402


def _rot(yaw_deg):
    a = np.radians(yaw_deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def test_rotation_between_recovers_a_known_rotation():
    rng = np.random.default_rng(0)
    B = rng.normal(size=(30, 3)) * 50
    M = _rot(37)
    np.testing.assert_allclose(lm.rotation_between(B @ M.T + 5.0, B), M, atol=1e-9)


def test_camera_velocity_is_forward_for_a_nose_first_drone_on_both_passes():
    # Track frame is the map frame turned 30 degrees; the drone flies east then
    # west at 8 m/s, always facing along its path (camera x axis = backwards).
    M = _rot(30)
    t = np.arange(0, 40, 0.2)
    x = np.where(t < 20, 8 * t, 160 - 8 * (t - 20))
    track = np.stack([x, 10 * np.sin(t / 7), np.full_like(t, 100)], -1)
    photo_t = np.array([3.0, 7.0, 12.0, 25.0, 31.0, 36.0])
    centres = np.stack([np.interp(photo_t, t, track[:, k]) for k in range(3)], -1) @ M.T
    R_cw = []
    for pt in photo_t:
        heading = 0.0 if pt < 20 else 180.0
        R_cw.append(M @ _rot(heading + 180))           # camera x points backwards
    v = lm.camera_velocities(np.array(R_cw), centres, photo_t, t, track)
    assert np.all(v[:, 0] < -7.5)                      # same sign on both passes
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 8.0, atol=0.6)


def test_fit_timing_recovers_dt_and_place_offsets():
    rng = np.random.default_rng(1)
    groups = ["A", "A", "A", "B", "B", "B"]
    v = np.column_stack([-rng.uniform(3, 12, 6), rng.normal(0, 0.1, 6)])
    offset = {"A": np.array([-0.2, 0.2]), "B": np.array([0.1, -0.3])}
    shifts = np.array([-0.11 * vi + offset[g] for vi, g in zip(v, groups)])
    dt, got, residual = lm.fit_timing(shifts, v, groups)
    assert dt == pytest.approx(0.11, abs=1e-9)
    for g in offset:
        np.testing.assert_allclose(got[g], offset[g], atol=1e-9)
    assert residual.max() < 1e-9


def test_place_strips_the_flight_number():
    assert lm.place("AMvalley03") == "AMvalley" and lm.place("HKisland01") == "HKisland"
