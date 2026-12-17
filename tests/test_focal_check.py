"""How firmly a flight fixes the focal length, and the warning built on it."""
import numpy as np
import pycolmap
import pytest
from scipy.spatial.transform import Rotation

from ziggurat_sfm import focal_check, pipeline, synthetic

W, H = 1000, 800
PARAMS = [1000.0, 500.0, 400.0, 0.01, -0.002]               # RADIAL f, cx, cy, k1, k2


def _model(poses, **kwargs):
    return synthetic.model_from_poses(poses, params=PARAMS, size=(W, H), **kwargs)


def _flight(heights=(60.0,), tilt=0.08, seed=1):
    """Survey lines at the given heights in turn, small random tilt."""
    poses = synthetic.lawnmower(rows=4, cols=6, spacing=(12.0, 18.0), altitude=60.0,
                                tilt=tilt, seed=seed, turn_around=True)
    out = []
    for k, (R, C) in enumerate(poses):
        C = C.copy()
        C[2] = heights[(k // 6) % len(heights)]
        out.append((R, C))
    return out


def test_matches_a_direct_dense_calculation():
    """Same quantity from the full information matrix, with every point kept
    and every derivative taken by brute force."""
    rec = _model(_flight()[:6], n_points=60)
    cam = next(iter(rec.cameras.values()))
    ids = sorted(rec.reg_image_ids())
    R0 = [rec.image(i).cam_from_world().rotation.matrix() for i in ids]
    C0 = [rec.image(i).projection_center() for i in ids]
    pids = sorted(rec.points3D)
    obs = [(ids.index(el.image_id), n) for n, pid in enumerate(pids)
           for el in rec.points3D[pid].track.elements]
    n_cam, n_pt, sigma, gps = len(ids), len(pids), 0.5, (2.0, 4.0)
    theta0 = np.concatenate([PARAMS, np.zeros(6 * n_cam),
                             np.concatenate([rec.points3D[p].xyz for p in pids])])
    for k in range(n_cam):
        theta0[5 + 6 * k + 3:5 + 6 * k + 6] = C0[k]

    def residuals(theta):
        camera = pycolmap.Camera(model="RADIAL", width=W, height=H, params=theta[:5])
        out = []
        for k, n in obs:
            d, C = theta[5 + 6 * k:8 + 6 * k], theta[8 + 6 * k:11 + 6 * k]
            X = theta[5 + 6 * n_cam + 3 * n:8 + 6 * n_cam + 3 * n]
            xc = R0[k] @ Rotation.from_rotvec(d).as_matrix() @ (X - C)
            out.append(np.asarray(camera.img_from_cam(xc[None]))[0])
        return np.concatenate(out) / sigma

    steps = np.where(np.arange(len(theta0)) < 5, 1e-5 * np.maximum(np.abs(theta0), 0.1), 1e-6)
    J = np.stack([(residuals(theta0 + h * e) - residuals(theta0 - h * e)) / (2 * h)
                  for h, e in zip(steps, np.eye(len(theta0)))], axis=1)
    Hm = J.T @ J
    for k in range(n_cam):
        b = 5 + 6 * k
        Hm[b:b + 3, b:b + 3] += np.eye(3) / 1e2
        Hm[b + 3:b + 6, b + 3:b + 6] += np.diag(1 / np.array([gps[0], gps[0], gps[1]]) ** 2)
    expected = 100 * np.sqrt(np.linalg.inv(Hm)[0, 0]) / PARAMS[0]
    got = focal_check.focal_uncertainty(rec, gps, pixel_sigma=sigma)
    assert got == pytest.approx(expected, rel=1e-3)


def test_height_changes_help_only_when_the_heights_are_known():
    """Two flying heights break the tie between focal length and depth only if
    the height difference is known: f and every depth can grow together while
    the cameras drift apart in height by a fraction of a metre, well inside
    consumer GPS error."""
    def sigma(heights, gps):
        return focal_check.focal_uncertainty(_model(_flight(heights)), gps, pixel_sigma=0.5)
    rtk, consumer = (0.03, 0.05), (2.0, 4.0)
    assert sigma((45.0, 75.0), rtk) < 0.8 * sigma((60.0,), rtk)
    assert sigma((45.0, 75.0), consumer) > 0.7 * sigma((60.0,), consumer)


def test_tilt_pins_down_the_focal_length():
    small = focal_check.focal_uncertainty(_model(_flight(tilt=0.02)), (2.0, 4.0), pixel_sigma=0.5)
    large = focal_check.focal_uncertainty(_model(_flight(tilt=0.2)), (2.0, 4.0), pixel_sigma=0.5)
    assert large < small


def test_exactly_straight_down_at_one_height_cannot_fix_it():
    poses = [(synthetic.look_at(np.array([x, y, 60.0]), np.array([x, y, 0.0])),
              np.array([x, y, 60.0])) for x in (-30, -15, 0, 15, 30) for y in (-18, 0, 18)]
    sigma = focal_check.focal_uncertainty(_model(poses), (2.0, 4.0), pixel_sigma=0.5)
    assert sigma > 5.0


def test_answer_scales_with_pixel_noise():
    rec = _model(_flight())
    one = focal_check.focal_uncertainty(rec, (2.0, 4.0), pixel_sigma=0.5)
    two = focal_check.focal_uncertainty(rec, (2.0, 4.0), pixel_sigma=1.0)
    assert two == pytest.approx(2 * one, rel=0.02)


def test_holding_the_optical_centre_cannot_loosen_the_focal_length():
    rec = _model(_flight())
    free = focal_check.focal_uncertainty(rec, (2.0, 4.0), pixel_sigma=0.5)
    held = focal_check.focal_uncertainty(rec, (2.0, 4.0), refine_principal_point=False,
                                         pixel_sigma=0.5)
    assert held <= free * (1 + 1e-9)


def test_cases_it_does_not_handle_return_none():
    assert focal_check.focal_uncertainty(_model(_flight(), cameras=2), (2.0, 4.0)) is None
    assert focal_check.focal_uncertainty(_model(_flight(), n_points=3), (2.0, 4.0)) is None
    assert focal_check.focal_uncertainty(_model(_flight()), (2.0, 4.0), max_images=10) is None


def _check(rec, refine_focal=True, warnings=()):
    report = {"warnings": list(warnings)}
    pipeline._check_focal(rec, report, refine_focal, True, pipeline.Config(), (2.0, 4.0),
                          lambda *_: None)
    return report


def test_weak_flight_gets_a_warning_and_a_strong_one_does_not():
    weak = _check(_model(_flight(tilt=0.02)))
    strong = _check(_model(_flight((40.0, 80.0), tilt=0.2), n_points=1500))
    assert weak["focal_uncertainty_pct"] > pipeline.Config().weak_focal_pct
    assert "fixes the focal length only weakly" in weak["warnings"][0]
    assert "follows the optical centre" in weak["warnings"][0]
    assert len(weak["focal_pct_per_centre_px"]) == 2
    assert strong["focal_uncertainty_pct"] < pipeline.Config().weak_focal_pct
    assert strong["warnings"] == []


def test_no_check_when_the_focal_length_was_held_and_no_double_warning():
    held = _check(_model(_flight(tilt=0.02)), refine_focal=False)
    assert held["focal_uncertainty_pct"] is None and held["warnings"] == []
    assert held["focal_pct_per_centre_px"] is None
    earlier = "focal length cannot be recovered from this flight"
    twice = _check(_model(_flight(tilt=0.02)), warnings=[earlier])
    assert twice["warnings"] == [earlier]


def test_pipeline_reports_it(reconstruction):
    _, report, _ = reconstruction
    assert report["focal_uncertainty_pct"] > 0


def test_centre_pull_predicts_what_adjustment_does():
    """Move the optical centre by 3 px, hold it, re-adjust: the focal length
    should move by about what the covariance predicts."""
    rec = _model(_flight(tilt=0.04), n_points=1500)
    pull = focal_check.centre_pull(rec, pixel_sigma=0.5)
    moved = pycolmap.Reconstruction(rec)
    cam = moved.cameras[1]
    p = np.array(cam.params)
    p[1] += 3.0
    cam.params = p
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_principal_point = False
    options.ceres.solver_options.max_num_iterations = 200
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in moved.reg_image_ids():
        config.add_image(image_id)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    pycolmap.create_default_bundle_adjuster(options, config, moved).solve()
    change = 100 * (moved.cameras[1].params[0] / PARAMS[0] - 1)
    assert abs(pull[0] * 3.0) > 0.1                       # a weak flight: a real effect
    assert change == pytest.approx(pull[0] * 3.0, rel=0.3)


def test_centre_pull_needs_a_free_centre_model():
    assert focal_check.centre_pull(_model(_flight(), cameras=2)) is None
    sigma, pull = focal_check.summary(_model(_flight()), (2.0, 4.0), refine_principal_point=False)
    assert sigma > 0 and pull is None


def test_summary_agrees_with_the_single_answers():
    rec = _model(_flight())
    sigma, pull = focal_check.summary(rec, (2.0, 4.0), pixel_sigma=0.5)
    assert sigma == pytest.approx(focal_check.focal_uncertainty(rec, (2.0, 4.0), pixel_sigma=0.5))
    np.testing.assert_allclose(pull, focal_check.centre_pull(rec, gps_sigma=(2.0, 4.0),
                                                             pixel_sigma=0.5))
