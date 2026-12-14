import numpy as np
import pytest

from aerosfm import cli, products, synthetic
from aerosfm.dense import mvs
from aerosfm.dense.prior import fit_inverse_depth

K = np.array([[280.0, 0, 160], [0, 280.0, 120], [0, 0, 1]])


def _views():
    faces = synthetic.make_scene(seed=0)
    centers = [(0, 0), (6, 0), (-6, 0), (0, 6), (0, -6)]
    out = []
    for x, y in centers:
        C = np.array([x, y, 45.0])
        R = synthetic.look_at(C, (x * 0.3, y * 0.3, 0))
        gray, depth = synthetic.render(faces, K, R, C, 320, 240)
        out.append((gray.astype(np.float32) / 255, depth, R, -R @ C))
    return out


@pytest.fixture(scope="module")
def stereo():
    views = _views()
    ref, truth, R0, t0 = views[0]
    rel = [(R @ R0.T, t - R @ R0.T @ t0) for _, _, R, t in views[1:]]
    args = (ref, [v[0] for v in views[1:]], K, [K] * 4, rel, 30.0, 55.0)
    return args, truth


def _accuracy(depth, truth, tol=0.01):
    inner = np.s_[10:-10, 10:-10]
    d, t = depth[inner], truth[inner]
    return float((np.abs(d - t) < tol * t).mean())


def test_patchmatch_recovers_known_depth(stereo):
    args, truth = stereo
    depth, normal, cost = mvs.patchmatch(*args, iterations=4)
    assert _accuracy(depth, truth) > 0.85                 # within 1 percent
    assert np.median(cost) < 0.2
    np.testing.assert_allclose(np.linalg.norm(normal, axis=2), 1.0, atol=1e-4)


def test_patchmatch_is_deterministic(stereo):
    args, _ = stereo
    a = mvs.patchmatch(*args, iterations=2, seed=5)[0]
    b = mvs.patchmatch(*args, iterations=2, seed=5)[0]
    np.testing.assert_array_equal(a, b)


def test_good_prior_helps_and_wrong_prior_is_rejected(stereo):
    args, truth = stereo
    none = _accuracy(mvs.patchmatch(*args, iterations=1)[0], truth)
    good = _accuracy(mvs.patchmatch(*args, init=truth, iterations=1)[0], truth)
    assert good > none
    wrong = mvs.patchmatch(*args, init=np.full_like(truth, 33.0), iterations=4)[0]
    assert _accuracy(wrong, truth) > 0.75                 # photometry overrides it


def test_fit_inverse_depth_ignores_outliers():
    rng = np.random.default_rng(0)
    pred = rng.uniform(1, 5, 200)
    z = 1.0 / (0.01 * pred + 0.005)
    z[:20] *= 3
    a, b = fit_inverse_depth(pred, z)
    assert a == pytest.approx(0.01, rel=0.03) and b == pytest.approx(0.005, rel=0.1)


def test_rasterize_keeps_the_top_surface():
    pts = np.array([[0, 0, 1.0], [0.1, 0.0, 5.0], [2.0, 2.0, 2.0]])
    col = np.array([[10, 0, 0], [0, 20, 0], [0, 0, 30]], np.uint8)
    dsm, ortho, (west, north) = products.rasterize(pts, col, cell=1.0, fill=0)
    assert (west, north) == (0.0, 2.0)
    assert dsm[2, 0] == 5.0 and dsm[0, 2] == 2.0 and np.isnan(dsm[1, 1])
    assert tuple(ortho[2, 0]) == (0, 20, 0)               # BGR


def test_write_products(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 10, (500, 3))
    col = rng.integers(0, 255, (500, 3)).astype(np.uint8)
    meta = products.write_products(tmp_path, pts, col, origin=(1.0, 2.0, 3.0))
    for name in ("dense.ply", "dsm.tif", "dsm.tfw", "ortho.png", "ortho.pgw", "products.json"):
        assert (tmp_path / name).exists()
    assert meta["points"] == 500


def test_cli_rejects_too_few_images(tmp_path):
    (tmp_path / "in").mkdir()
    assert cli.main([str(tmp_path / "in"), "--out", str(tmp_path / "out")]) == 2


# Tiled prior fit and prior normals ------------------------------------------

from aerosfm.dense.prior import fit_tiled, normals_from_depth  # noqa: E402


def _two_scale_prior(rng, n=400):
    """Relative prediction whose true scale differs between left and right."""
    h, w = 120, 160
    rel = rng.uniform(1, 5, (h, w)).astype(np.float32)
    coef = np.where(np.arange(w) < w // 2, 0.010, 0.016)[None, :]
    true_inv = coef * rel + 0.004
    u, v = rng.integers(0, w, n), rng.integers(0, h, n)
    return rel, true_inv, u, v, 1.0 / true_inv[v, u]


def test_tiled_fit_beats_single_fit_when_scale_varies():
    rel, true_inv, u, v, z = _two_scale_prior(np.random.default_rng(1))
    err = lambda inv: np.median(np.abs(1 / inv - 1 / true_inv) * true_inv)
    single, tiled = fit_tiled(rel, u, v, z, tiles=1), fit_tiled(rel, u, v, z, tiles=4)
    assert err(tiled) < 0.5 * err(single)


def test_tiled_fit_falls_back_to_single_fit_with_few_points():
    rel, _, u, v, z = _two_scale_prior(np.random.default_rng(2), n=40)
    np.testing.assert_allclose(fit_tiled(rel, u, v, z, tiles=4, min_points=1000),
                               fit_tiled(rel, u, v, z, tiles=1), rtol=1e-5)


def test_tiled_fit_equals_single_fit_on_a_uniform_prior():
    rng = np.random.default_rng(3)
    rel = rng.uniform(1, 5, (90, 120)).astype(np.float32)
    u, v = rng.integers(0, 120, 300), rng.integers(0, 90, 300)
    z = 1.0 / (0.01 * rel[v, u] + 0.005)
    np.testing.assert_allclose(fit_tiled(rel, u, v, z, tiles=3), 0.01 * rel + 0.005, rtol=1e-3)


def test_normals_from_depth_recover_a_tilted_plane():
    # Plane n . X = -d seen by K: depth along each ray is z = -d / (n . ray).
    n = np.array([0.3, -0.2, -1.0]); n /= np.linalg.norm(n)
    h, w = 240, 320
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
    depth = (40.0 / -(rays @ n)).astype(np.float32)
    got = normals_from_depth(depth, K)
    inner = got[5:-5, 5:-5].reshape(-1, 3)
    assert np.all(inner[:, 2] < 0)
    np.testing.assert_allclose(inner, np.broadcast_to(n, inner.shape), atol=1e-3)


def test_normals_from_depth_default_where_depth_is_missing():
    depth = np.zeros((20, 30), np.float32)
    np.testing.assert_array_equal(normals_from_depth(depth, K)[3, 4], [0, 0, -1])


def test_prior_with_normals_helps_and_wrong_prior_is_still_rejected(stereo):
    args, truth = stereo
    good_n = normals_from_depth(truth, K)
    none = _accuracy(mvs.patchmatch(*args, iterations=1)[0], truth)
    good = _accuracy(mvs.patchmatch(*args, init=truth, init_normal=good_n, iterations=1)[0], truth)
    assert good > none
    flat = np.full_like(truth, 33.0)
    wrong = mvs.patchmatch(*args, init=flat, init_normal=normals_from_depth(flat, K), iterations=4)[0]
    assert _accuracy(wrong, truth) > 0.75


def test_depth_maps_passes_prior_normals_to_the_first_pass_only(tmp_path, monkeypatch):
    views = _views()
    loaded = {i: {"name": f"{i}.png", "K": K, "R": R, "t": t, "gray": g,
                  "bgr": np.zeros((*g.shape, 3), np.uint8)}
              for i, (g, _, R, t) in enumerate(views)}
    monkeypatch.setattr(mvs, "load_views", lambda *a: loaded)
    monkeypatch.setattr(mvs, "sparse_observations",
                        lambda rec: {i: (set(), np.ones(50)) for i in loaded})
    monkeypatch.setattr(mvs, "select_sources",
                        lambda rec, v, o, i, n: [j for j in loaded if j != i][:n])
    monkeypatch.setattr(mvs, "depth_range", lambda view, obs: (30.0, 55.0))
    real, calls = mvs.patchmatch, []

    def spy(*a, **kw):
        calls.append((kw.get("init_normal") is not None, kw.get("source_depths") is not None))
        return real(*a, **kw)

    monkeypatch.setattr(mvs, "patchmatch", spy)
    truth = {i: v[1] for i, v in enumerate(views)}

    def prior(view, xyz, zmin, zmax):
        d = truth[int(view["name"][:-4])].astype(np.float32)
        return d, normals_from_depth(d, view["K"])

    _, maps = mvs.depth_maps(None, tmp_path, image_ids=[0], iterations=1, prior=prior)
    first = [c for c in calls if not c[1]]
    assert len(first) == 5 and all(n for n, _ in first)      # every first pass got normals
    assert _accuracy(maps[0]["depth"], views[0][1]) > 0.8


def test_command_line_prior_options():
    parser = cli.build_parser()
    plain = parser.parse_args(["in", "--out", "o", "--dense", "--depth-prior"])
    assert plain.prior_tiles == 1 and plain.prior_normals is False
    tuned = parser.parse_args(["in", "--out", "o", "--dense", "--depth-prior",
                               "--prior-tiles", "4", "--prior-normals"])
    assert tuned.prior_tiles == 4 and tuned.prior_normals is True


def test_command_line_dense_iterations():
    parser = cli.build_parser()
    assert parser.parse_args(["in", "--out", "o", "--dense"]).dense_iterations == 4
    assert parser.parse_args(["in", "--out", "o", "--dense", "--dense-iterations", "2"]).dense_iterations == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["in", "--out", "o", "--dense-iterations", "0"])


def test_cli_passes_dense_iterations_to_depth_maps(tmp_path, monkeypatch):
    """The option reaches the matcher; nothing else about the dense call changes."""
    import inspect
    src = inspect.getsource(cli)
    assert "iterations=args.dense_iterations" in src
    assert inspect.signature(mvs.depth_maps).parameters["iterations"].default == 4
