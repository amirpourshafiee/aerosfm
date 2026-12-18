import numpy as np

from ziggurat_sfm import ground


def _layered_road(rng, n=30000, offsets=(-0.15, 0.0, 0.08), sigma=0.01):
    xy = rng.uniform(-30, 30, (n, 2))
    z = rng.choice(offsets, n) + rng.normal(0, sigma, n)
    return np.c_[xy, z]


def test_fit_plane_finds_a_tilted_road_among_clutter():
    rng = np.random.default_rng(0)
    road = _layered_road(rng)
    tilt = np.radians(50)
    R = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    clutter = rng.uniform(-30, 30, (10000, 3))
    P = np.vstack([road, clutter]) @ R.T
    n, a, frac = ground.fit_plane(P)
    assert abs(abs(n @ (R @ [0, 0, 1])) - 1) < 0.01 and frac > 0.3


def test_snapping_collapses_three_sheets_into_one_plane():
    rng = np.random.default_rng(1)
    P = _layered_road(rng)
    n, a, _ = ground.fit_plane(P, tolerance=0.3)
    snapped, moved = ground.snap_to_plane(P, n, a, 0.3)
    assert moved > 0.9 * len(P)
    assert np.ptp((snapped - a) @ n) < 1e-9                 # all on one plane now
    assert np.ptp(P[:, 2]) > 0.2                            # and they were not before


def test_snapping_leaves_far_points_alone():
    rng = np.random.default_rng(2)
    P = np.vstack([_layered_road(rng), [[0, 0, 5.0], [3, 3, -4.0]]])
    n, a, _ = ground.fit_plane(P, tolerance=0.3)
    snapped, _ = ground.snap_to_plane(P, n, a, 0.3)
    assert np.allclose(snapped[-2:], P[-2:])


def test_snapping_along_rays_removes_streaks_that_point_away_from_the_camera():
    rng = np.random.default_rng(3)
    cam = np.array([0.0, -20.0, 10.0])
    truth = np.c_[rng.uniform(-10, 10, 4000), rng.uniform(0, 30, 4000), np.zeros(4000)]
    ray = truth - cam
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    noisy = truth + ray * rng.normal(0, 0.3, (4000, 1))             # depth error only, along the ray
    n, a = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    along, _ = ground.snap_along_rays(noisy, np.tile(cam, (4000, 1)), n, a, 1.5)
    flat, _ = ground.snap_to_plane(noisy, n, a, 1.5)
    err_ray = np.linalg.norm(along - truth, axis=1).mean()
    err_flat = np.linalg.norm(flat - truth, axis=1).mean()
    assert np.ptp(along[:, 2]) < 1e-9
    assert err_ray < 0.5 * err_flat


def test_snap_verdict_refuses_no_ground_and_a_scene_that_is_all_plane():
    assert ground.snap_verdict(0.45)[0]
    ok, why = ground.snap_verdict(0.1)
    assert not ok and "no dominant ground" in why
    ok, why = ground.snap_verdict(0.9998)
    assert not ok and "no relief" in why
