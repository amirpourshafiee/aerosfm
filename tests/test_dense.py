import numpy as np
import pytest

from ziggurat_sfm import cli, products, synthetic
from ziggurat_sfm.dense import mvs
from ziggurat_sfm.dense.prior import fit_inverse_depth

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

from ziggurat_sfm.dense.prior import fit_tiled, normals_from_depth  # noqa: E402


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
    assert parser.parse_args(["in", "--out", "o", "--dense"]).dense_iterations is None   # 2 with coarse, else 4
    assert parser.parse_args(["in", "--out", "o", "--dense", "--dense-iterations", "2"]).dense_iterations == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["in", "--out", "o", "--dense-iterations", "0"])


def test_cli_passes_dense_iterations_to_depth_maps(tmp_path, monkeypatch):
    """The option reaches the matcher; nothing else about the dense call changes."""
    import inspect
    src = inspect.getsource(cli)
    assert "args.dense_iterations or (2 if coarse else 4)" in src
    assert inspect.signature(mvs.depth_maps).parameters["iterations"].default == 4


# ---- coarse to fine matching -------------------------------------------------

def _view_dicts():
    views = _views()
    return [{"name": f"{i}.png", "K": K, "R": R, "t": t, "gray": g.astype(np.float32),
             "bgr": np.zeros((*g.shape, 3), np.uint8)} for i, (g, _, R, t) in enumerate(views)]


def test_scaled_view_keeps_the_projection_geometry():
    view = _view_dicts()[0]
    gray, K2 = mvs.scaled_view(view, 0.5)
    assert gray.shape == (120, 160) and gray.dtype == np.float32
    X = np.array([3.0, -2.0, 40.0])
    full = K @ X
    half = K2 @ X
    np.testing.assert_allclose(half[:2] / half[2], 0.5 * full[:2] / full[2], rtol=1e-9)
    same, K1 = mvs.scaled_view(view, 1.0)
    assert same is view["gray"] and K1 is view["K"]


def test_upsample_state_gives_unit_normals_and_keeps_depth_jumps():
    depth = np.array([[10.0, 10.0, 20.0, 20.0]] * 2, np.float32)
    normal = np.zeros((2, 4, 3), np.float32)
    normal[..., 2] = -2.0                                  # not unit length on purpose
    d, n = mvs.upsample_state(depth, normal, (4, 8))
    assert d.shape == (4, 8) and n.shape == (4, 8, 3)
    assert set(np.unique(d)) == {10.0, 20.0}               # no blended values
    np.testing.assert_allclose(np.linalg.norm(n, axis=2), 1.0, atol=1e-6)


def test_coarse_to_fine_without_levels_is_plain_patchmatch(stereo):
    args, _ = stereo
    ref, sources, K_ref, K_src, rel, zmin, zmax = args
    view = {"gray": ref, "K": K_ref}
    srcs = [{"gray": g, "K": k} for g, k in zip(sources, K_src)]
    a = mvs.coarse_to_fine(view, srcs, rel, zmin, zmax, [], [3], seed=7)[0]
    b = mvs.patchmatch(*args, iterations=3, seed=7)[0]
    np.testing.assert_array_equal(a, b)


def test_coarse_to_fine_recovers_known_depth_with_one_full_size_iteration(stereo):
    args, truth = stereo
    ref, sources, K_ref, K_src, rel, zmin, zmax = args
    view = {"gray": ref, "K": K_ref}
    srcs = [{"gray": g, "K": k} for g, k in zip(sources, K_src)]
    depth, normal, cost = mvs.coarse_to_fine(view, srcs, rel, zmin, zmax, [0.5], [4, 1], seed=3)
    assert depth.shape == truth.shape and normal.shape == truth.shape + (3,)
    assert _accuracy(depth, truth) > 0.8
    np.testing.assert_allclose(np.linalg.norm(normal, axis=2), 1.0, atol=1e-4)
    again = mvs.coarse_to_fine(view, srcs, rel, zmin, zmax, [0.5], [4, 1], seed=3)[0]
    np.testing.assert_array_equal(depth, again)           # deterministic


def test_coarse_to_fine_rejects_a_wrong_iteration_list(stereo):
    args, _ = stereo
    ref, sources, K_ref, K_src, rel, zmin, zmax = args
    view = {"gray": ref, "K": K_ref}
    srcs = [{"gray": g, "K": k} for g, k in zip(sources, K_src)]
    with pytest.raises(AssertionError):
        mvs.coarse_to_fine(view, srcs, rel, zmin, zmax, [0.5], [4], seed=1)


def _patched_scene(monkeypatch):
    loaded = dict(enumerate(_view_dicts()))
    monkeypatch.setattr(mvs, "load_views", lambda *a: loaded)
    monkeypatch.setattr(mvs, "sparse_observations",
                        lambda rec: {i: (set(), np.ones(50)) for i in loaded})
    monkeypatch.setattr(mvs, "select_sources",
                        lambda rec, v, o, i, n: [j for j in loaded if j != i][:n])
    monkeypatch.setattr(mvs, "depth_range", lambda view, obs: (30.0, 55.0))


def test_depth_maps_coarse_levels_add_smaller_matches_before_each_full_size_one(tmp_path, monkeypatch):
    _patched_scene(monkeypatch)
    real, shapes = mvs.patchmatch, []

    def spy(ref, *a, **kw):
        shapes.append((ref.shape, kw.get("source_depths") is not None, kw["iterations"]))
        return real(ref, *a, **kw)

    monkeypatch.setattr(mvs, "patchmatch", spy)
    _, maps = mvs.depth_maps(None, tmp_path, image_ids=[0], iterations=1, coarse_levels=2,
                             coarse_iterations=3, geometric_iterations=2)
    first = [s for s in shapes if not s[1]]
    assert len(first) == 5 * 3                              # per view: 1/4, 1/2, full
    assert first[:3] == [((60, 80), False, 3), ((120, 160), False, 3), ((240, 320), False, 1)]
    assert [s for s in shapes if s[1]] == [((240, 320), True, 2)]   # second pass: full size only
    assert _accuracy(maps[0]["depth"], _views()[0][1]) > 0.7


def test_depth_maps_default_has_no_coarse_levels(tmp_path, monkeypatch):
    import inspect
    p = inspect.signature(mvs.depth_maps).parameters
    assert p["coarse_levels"].default == 0 and p["geometric_iterations"].default is None


def test_command_line_coarse_levels():
    parser = cli.build_parser()
    assert parser.parse_args(["in", "--out", "o", "--dense"]).coarse_levels == 0      # off by default
    assert parser.parse_args(["in", "--out", "o", "--dense", "--coarse-levels", "1"]).coarse_levels == 1
    with pytest.raises(SystemExit):
        parser.parse_args(["in", "--out", "o", "--coarse-levels", "4"])


def test_cli_passes_coarse_levels_to_depth_maps():
    import inspect
    src = inspect.getsource(cli)
    assert "coarse_levels=coarse" in src and "geometric_iterations=iterations if coarse else None" in src
    assert "coarse = args.coarse_levels if prior is None else 0" in src      # the prior wins


def test_candidates_that_land_outside_the_source_image_cost_the_most(stereo):
    """The matcher stops early on a plane whose patch mostly leaves the source image."""
    args, _ = stereo
    ref, sources, K_ref, K_src, rel, zmin, zmax = args
    far = [(R, t + np.array([1e5, 0.0, 0.0])) for R, t in rel]
    _, _, cost = mvs.patchmatch(ref, sources, K_ref, K_src, far, zmin, zmax, iterations=2)
    assert cost.min() > 1.9                               # BAD everywhere
