import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ziggurat_sfm import georef, metrics


def _random_sim3(seed):
    rng = np.random.default_rng(seed)
    return 2.5, Rotation.random(random_state=seed).as_matrix(), rng.uniform(-10, 10, 3)


def test_umeyama_recovers_transform():
    s, R, t = _random_sim3(3)
    src = np.random.default_rng(0).normal(size=(30, 3))
    s2, R2, t2 = georef.umeyama(src, georef.apply_sim3(s, R, t, src))
    assert s2 == pytest.approx(s)
    np.testing.assert_allclose(R2, R, atol=1e-9)
    np.testing.assert_allclose(t2, t, atol=1e-9)


def test_robust_sim3_ignores_gps_outliers():
    s, R, t = _random_sim3(5)
    src = np.random.default_rng(1).uniform(-50, 50, size=(60, 3))
    dst = georef.apply_sim3(s, R, t, src)
    dst[:6] += 80.0                                  # 10 percent gross outliers
    s2, R2, t2 = georef.robust_sim3(src, dst)
    err = np.linalg.norm(georef.apply_sim3(s2, R2, t2, src[6:]) - dst[6:], axis=1)
    assert err.max() < 1.0


def test_umeyama_needs_three_points():
    with pytest.raises(ValueError):
        georef.umeyama(np.zeros((2, 3)), np.zeros((2, 3)))


def _poses(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return {f"{i:02d}": (Rotation.random(random_state=i).as_matrix(), rng.uniform(-5, 5, 3))
            for i in range(n)}


def test_metrics_are_invariant_to_global_similarity():
    gt = _poses()
    s, R, t = _random_sim3(9)
    est = {n: (Rc @ R.T, georef.apply_sim3(s, R, t, c[None])[0]) for n, (Rc, c) in gt.items()}
    res = metrics.evaluate_poses(est, gt)
    assert res["auc@1"] == pytest.approx(100, abs=0.1)
    assert res["ate_rmse"] == pytest.approx(0, abs=1e-8)


def test_missing_images_are_penalized():
    gt = _poses()
    est = {n: gt[n] for n in list(gt)[:4]}
    res = metrics.evaluate_poses(est, gt)
    assert res["registered"] == 4
    assert res["auc@5"] == pytest.approx(100 * 6 / 28, abs=0.1)     # 6 of 28 pairs


def test_pose_auc_definition():
    auc = metrics.pose_auc([0.0, 0.5, 2.0, 10.0], thresholds=(1, 5))
    assert auc[1] == pytest.approx(100 * (1 + 0.5) / 4)
    assert auc[5] == pytest.approx(100 * (5 + 4.5 + 3) / 20)
