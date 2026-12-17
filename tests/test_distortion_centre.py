"""The bundle adjustment that frees the lens distortion centre."""
import pathlib
import sys

import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import synthetic

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import distortion_centre as dc  # noqa: E402

PARAMS = (1000.0, 500.0, 400.0, 0.05, -0.01)


def _problem(true_intr, tilt=0.2, n_points=2500):
    poses = synthetic.lawnmower(rows=4, cols=6, spacing=(12.0, 18.0), altitude=60.0,
                                tilt=tilt, seed=1, turn_around=True)
    rec = synthetic.model_from_poses(poses, n_points=n_points, params=PARAMS, size=(1000, 800))
    priors = {rec.image(i).name: rec.image(i).projection_center() for i in rec.reg_image_ids()}
    prob, _ = dc.problem_from_model(rec, priors, (0.05, 0.05))
    xc = np.einsum('nij,nj->ni', prob.R[prob.cams], prob.X[prob.pts] - prob.C[prob.cams])
    prob.xy = dc.project_cam(xc, np.asarray(true_intr, float))
    return prob


def test_centred_model_is_colmap_radial():
    cam = pycolmap.Camera(model="RADIAL", width=1000, height=800, params=list(PARAMS))
    xc = np.random.default_rng(0).uniform([-20, -15, 50], [20, 15, 70], (200, 3))
    np.testing.assert_allclose(dc.project_cam(xc, np.r_[PARAMS, 0.0, 0.0]),
                               np.asarray(cam.img_from_cam(xc)), atol=1e-9)


def test_exact_data_stays_put():
    prob = _problem(np.r_[PARAMS, 0.0, 0.0])
    assert prob.rms() < 1e-9
    prob.solve(dc.LOCKED, iterations=5)
    assert prob.rms() < 1e-6
    np.testing.assert_allclose(prob.intr[:5], PARAMS, rtol=1e-6)


def test_recovers_a_known_distortion_centre():
    truth = np.r_[PARAMS, 12.0, -18.0]
    prob = _problem(truth)
    prob.intr = np.r_[PARAMS[0] * 1.004, PARAMS[1:], 0.0, 0.0]
    prob.solve(dc.FREE, iterations=60)
    assert prob.rms() < 0.01
    np.testing.assert_allclose(prob.intr[5:], truth[5:], atol=0.5)
    assert prob.intr[0] == pytest.approx(PARAMS[0], rel=1e-4)


def test_locked_model_cannot_fit_a_decentred_lens():
    prob = _problem(np.r_[PARAMS, 12.0, -18.0])
    prob.solve(dc.LOCKED, iterations=40)
    assert prob.rms() > 0.02
