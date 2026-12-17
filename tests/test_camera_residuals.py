"""Finding what the camera model leaves behind in the reprojection errors."""
import pathlib
import sys

import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import synthetic

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import camera_residuals as cr  # noqa: E402

PARAMS = (1000.0, 500.0, 400.0, 0.01, -0.002)
SIZE = (1000, 800)


def _poses():
    return synthetic.lawnmower(rows=4, cols=6, spacing=(12.0, 18.0), altitude=60.0,
                               tilt=0.08, seed=1, turn_around=True)


def _disturbed(shift):
    """Exact model whose keypoints are then moved by shift(x, y) -> (dx, dy)."""
    rec = synthetic.model_from_poses(_poses(), n_points=3000, params=PARAMS, size=SIZE)
    for i in rec.reg_image_ids():
        for p in rec.image(i).points2D:
            p.xy = p.xy + np.asarray(shift(*p.xy))
    return rec


def test_exact_model_leaves_nothing():
    rows = cr.residual_rows(synthetic.model_from_poses(_poses(), params=PARAMS, size=SIZE))
    assert np.abs(rows[:, 2:4]).max() < 1e-6


def test_radial_wiggle_is_recovered_and_called_radial():
    centre = np.array(PARAMS[1:3])
    wiggle = lambda r: 0.5 * np.sin(r / 60.0)

    def shift(x, y):
        d = np.array([x, y]) - centre
        r = np.linalg.norm(d)
        return wiggle(r) * d / max(r, 1e-9)

    rows = cr.residual_rows(_disturbed(shift))
    radii, mean = cr.radial_profile(rows, centre, min_count=20)
    np.testing.assert_allclose(mean, wiggle(radii), atol=0.08)
    shares = cr.pattern_shares(rows, SIZE, centre)
    assert shares["radius_radial_part"] > 80 and shares["radius_tangential_part"] < 5


def test_random_noise_has_no_pattern():
    rng = np.random.default_rng(3)
    rows = cr.residual_rows(_disturbed(lambda x, y: rng.normal(0, 0.5, 2)))
    shares = cr.pattern_shares(rows, SIZE, PARAMS[1:3], cells=8)
    assert shares["position"] < 10 and shares["radius_radial_part"] < 10


def test_tangential_distortion_is_named():
    f, cx, cy = PARAMS[:3]

    def shift(x, y):
        xn, yn = (x - cx) / f, (y - cy) / f
        r2 = xn * xn + yn * yn
        p1, p2 = 4e-4, -3e-4
        return f * np.array([2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn),
                             p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn])

    rows = cr.residual_rows(_disturbed(shift))
    cam = pycolmap.Camera(model="RADIAL", width=SIZE[0], height=SIZE[1], params=list(PARAMS))
    terms, share = cr.parametric_fit(rows, cam)
    assert terms["p1"] == pytest.approx(4e-4, rel=0.05)
    assert terms["p2"] == pytest.approx(-3e-4, rel=0.05)
    assert share > 95
