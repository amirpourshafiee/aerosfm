import numpy as np
import pytest

from ziggurat_sfm import products
from ziggurat_sfm.viewer.surface import build_heightfield, triangles


def _scene(seed=0, n=500_000):
    """Gentle ground, a 8 m tall box building, noise, a small and a big hole, far spikes."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 80, n)
    truth = lambda X, Y: 0.02 * X + 0.5 * np.sin(Y / 10) + 8 * ((X > 30) & (X < 50) & (Y > 20) & (Y < 45))
    z = truth(x, y) + rng.normal(0, 0.05, n)
    small = (x > 70) & (x < 71.5) & (y > 10) & (y < 11.5)
    big = (x > 5) & (x < 30) & (y > 55) & (y < 78)
    keep = ~small & ~big
    pts = np.c_[x, y, z][keep]
    cols = np.c_[x * 2.5, y * 3, np.full(n, 90)][keep].astype(np.uint8)
    spikes = np.c_[rng.uniform(0, 100, 300), rng.uniform(0, 80, 300), rng.uniform(40, 60, 300)]
    pts = np.vstack([pts, spikes])
    cols = np.vstack([cols, np.full((300, 3), 255, np.uint8)])
    return pts, cols, truth


def _centres(f):
    X = f["x0"] + (np.arange(f["nx"]) + 0.5) * f["cell"]
    Y = f["y0"] + (np.arange(f["ny"]) + 0.5) * f["cell"]
    return np.meshgrid(X, Y)


def test_heightfield_follows_the_ground_and_the_building():
    pts, cols, truth = _scene()
    f = build_heightfield(pts, cols)
    XX, YY = _centres(f)
    ok = ~np.isnan(f["z"])
    err = np.abs(f["z"] - truth(XX, YY))
    # edges of the building are legitimately off by about a cell; judge the interior
    inner = ok & ~((np.abs(XX - 30) < 1) | (np.abs(XX - 50) < 1)) | ok & ((YY < 18) | (YY > 47))
    assert np.median(err[ok]) < 0.05
    assert np.percentile(err[inner], 99) < 0.5


def test_spikes_are_removed_and_holes_are_handled():
    pts, cols, _ = _scene()
    f = build_heightfield(pts, cols)
    XX, YY = _centres(f)
    ok = ~np.isnan(f["z"])
    assert np.nanmax(f["z"]) < 12                       # far spikes at z 40 to 60 are gone
    small = (XX > 70.3) & (XX < 71.2) & (YY > 10.3) & (YY < 11.2)
    big = (XX > 8) & (XX < 27) & (YY > 58) & (YY < 75)
    assert ok[small].mean() > 0.95                      # a small gap is filled
    assert ok[big].mean() == 0                          # a big gap is not invented
    assert triangles(f) > 0 and f["rgb"].shape == (f["ny"], f["nx"], 3)


def test_colours_come_from_the_points():
    pts, cols, _ = _scene()
    f = build_heightfield(pts, cols)
    XX, YY = _centres(f)
    ok = ~np.isnan(f["z"])
    assert np.abs(f["rgb"][..., 0].astype(float)[ok] - np.clip(XX[ok] * 2.5, 0, 255)).mean() < 6


def test_too_few_points_gives_nothing():
    assert build_heightfield(np.zeros((10, 3)), np.zeros((10, 3), np.uint8)) is None


def test_cell_count_is_bounded():
    pts, cols, _ = _scene(n=200_000)
    f = build_heightfield(pts, cols, max_cells=20_000)
    assert f["nx"] * f["ny"] <= 25_000


def test_export_carries_the_surface(reconstruction, scene, tmp_path):
    from ziggurat_sfm.viewer import export
    from tests.test_viewer import _array, _split

    _, _, work = reconstruction
    pts, cols, _ = _scene(n=100_000)
    dense = tmp_path / "dense.ply"
    products.write_ply(dense, pts, cols)
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", dense_ply=dense, max_dense=5000)
    _, meta, blob = _split(out)
    S = meta["surface"]
    z = _array(meta, blob, "surface_z", np.float32).reshape(S["ny"], S["nx"])
    assert np.isfinite(z).sum() > 0 and S["triangles"] > 0
    assert _array(meta, blob, "surface_rgb", np.uint8).size == S["nx"] * S["ny"] * 3
    assert meta["dense_count"] == 5000                  # the point layer is still thinned
    off = export.write_viewer(tmp_path / "w.html", work / "sparse", dense_ply=dense, surface=False)
    assert _split(off)[1]["surface"] is None


def test_browser_builds_the_mesh(reconstruction, scene, tmp_path):
    import shutil

    sync_api = pytest.importorskip("playwright.sync_api")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        pytest.skip("no Chrome or Chromium installed")
    from ziggurat_sfm.viewer import export

    _, _, work = reconstruction
    pts, cols, _ = _scene(n=100_000)
    dense = tmp_path / "dense.ply"
    products.write_ply(dense, pts, cols)
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", dense_ply=dense)
    errors = []
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome, args=[
            "--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = b.new_page(viewport={"width": 1000, "height": 700})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(out.as_uri())
        page.wait_for_function("window.__viewer !== undefined", timeout=20000)
        m = page.evaluate("window.__viewer.mesh()")
        assert m["visible"] and m["triangles"] > 1000
        for mode in ("height", "grey", "rgb"):
            page.select_option("#c-surface", mode)
        page.keyboard.press("u")
        assert not page.evaluate("window.__viewer.mesh().visible")
        b.close()
    assert errors == []


def test_browser_walk_mode_and_minimap(reconstruction, scene, tmp_path):
    """Place an observer on the surface, glide to another spot, look around, and leave again."""
    import shutil

    sync_api = pytest.importorskip("playwright.sync_api")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        pytest.skip("no Chrome or Chromium installed")
    from ziggurat_sfm.viewer import export

    _, _, work = reconstruction
    pts, cols, _ = _scene(n=100_000)
    dense = tmp_path / "dense.ply"
    products.write_ply(dense, pts, cols)
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", dense_ply=dense)
    errors = []
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome, args=[
            "--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = b.new_page(viewport={"width": 1000, "height": 700})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(out.as_uri())
        page.wait_for_function("window.__viewer !== undefined", timeout=20000)
        info = page.evaluate("window.__viewer.mesh()")
        assert info["triangles"] > 1000
        page.wait_for_function("document.getElementById('loading').style.display === 'none'", timeout=10000)
        page.keyboard.press("v")                                    # armed: the next click places the observer
        assert page.evaluate("window.__viewer.walk.armed")
        # screen position of a point known to lie on the surface (the scene centre need not)
        sx, sy = page.evaluate("""(() => { const v = window.__viewer, c = v.camera, V = c.position.constructor;
            const p = new V(0, 0, v.groundAt(0, 0)).project(c); return [(p.x * 0.5 + 0.5) * innerWidth, (1 - (p.y * 0.5 + 0.5)) * innerHeight]; })()""")
        page.mouse.click(sx, sy)
        page.wait_for_function("window.__viewer.walk.on", timeout=5000)
        assert page.evaluate("!document.getElementById('minimap').hidden")
        w0 = page.evaluate("({x: window.__viewer.walk.x, y: window.__viewer.walk.y})")
        ground = page.evaluate("window.__viewer.groundAt(window.__viewer.walk.x, window.__viewer.walk.y)")
        cam_z = page.evaluate("window.__viewer.camera.position.z")
        assert cam_z == pytest.approx(ground + float(page.input_value("#s-eye")), abs=1e-3)   # eye above the surface
        # double click glide to a point 6 units away and arrive there, facing the direction of travel
        page.evaluate("window.__viewer.glideTo(window.__viewer.walk.x + 6, window.__viewer.walk.y)")
        page.wait_for_function("window.__viewer.walk.glide === null", timeout=8000)
        w1 = page.evaluate("({x: window.__viewer.walk.x, y: window.__viewer.walk.y, yaw: window.__viewer.walk.yaw})")
        assert w1["x"] - w0["x"] == pytest.approx(6, abs=1e-6) and abs(w1["yaw"]) < 1e-6
        # keyboard movement and the minimap jump
        page.keyboard.down("w"); page.wait_for_timeout(400); page.keyboard.up("w")
        assert page.evaluate("window.__viewer.walk.x") > w1["x"]
        page.evaluate("window.__viewer.setObserver(window.__viewer.walk.x - 3, window.__viewer.walk.y, 1.0)")
        assert page.evaluate("window.__viewer.walk.yaw") == pytest.approx(1.0)
        assert page.evaluate("window.__viewer.setObserver(1e9, 1e9, 0)") is False        # off the surface is refused
        page.keyboard.press("Escape")
        assert page.evaluate("!window.__viewer.walk.on") and page.evaluate("document.getElementById('minimap').hidden")
        b.close()
    assert errors == []


def _city(seed=1, n=900_000):
    """Flat ground, a rotated 24 x 14 m grey building (7 m), a round grey tank (r 5 m, 6 m),
    a green tree (r 5 m, 8 m), noise on everything."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 120, n), rng.uniform(0, 90, n)
    z = np.zeros(n)
    col = np.tile(np.array([120, 110, 90], np.uint8), (n, 1))
    a = np.deg2rad(20)
    u = (x - 40) * np.cos(a) + (y - 45) * np.sin(a)
    v = -(x - 40) * np.sin(a) + (y - 45) * np.cos(a)
    bld = (np.abs(u) < 12) & (np.abs(v) < 7)
    tank = (x - 90) ** 2 + (y - 30) ** 2 < 25
    tree = (x - 80) ** 2 + (y - 70) ** 2 < 25
    z[bld], z[tank], z[tree] = 7, 6, 8
    col[bld] = col[tank] = (170, 170, 175)
    col[tree] = (30, 110, 30)
    z += rng.normal(0, 0.12, n) + np.where(bld, rng.normal(0, 0.3, n), 0)
    return np.c_[x, y, z], col, dict(bld=bld, tank=tank, tree=tree)


def test_shape_prior_snaps_man_made_objects_and_leaves_trees():
    pts, cols, _ = _city()
    raw = build_heightfield(pts, cols, shapes=False)
    f = build_heightfield(pts, cols, shapes=True)
    s = f["stats"]["shapes"]
    assert s["objects"] == 2 and s["rectangles"] == 1 and s["circles"] == 1 and s["left_alone"] == 0
    XX, YY = _centres(f)
    a = np.deg2rad(20)
    u = (XX - 40) * np.cos(a) + (YY - 45) * np.sin(a)
    v = -(XX - 40) * np.sin(a) + (YY - 45) * np.cos(a)
    roof = (np.abs(u) < 10) & (np.abs(v) < 5)
    assert np.nanstd(f["z"][roof]) < 0.5 * np.nanstd(raw["z"][roof])       # flatter top than raw
    assert abs(np.nanmedian(f["z"][roof]) - 7) < 0.4
    tree = ((XX - 80) ** 2 + (YY - 70) ** 2) < 16
    assert abs(np.nanmedian(f["z"][tree]) - np.nanmedian(raw["z"][tree])) < 0.5   # trees untouched
    # the outline is sharper: fewer cells in the slope between ground and roof
    ring = lambda g: ((g > 1.0) & (g < 6.0)).sum()
    assert ring(np.nan_to_num(f["z"])[(np.abs(u) < 14) & (np.abs(v) < 9)]) <= \
        ring(np.nan_to_num(raw["z"])[(np.abs(u) < 14) & (np.abs(v) < 9)])


def test_shape_prior_can_be_switched_off_and_ignores_low_things():
    pts, cols, _ = _city()
    assert "shapes" not in build_heightfield(pts, cols, shapes=False)["stats"]
    pts[:, 2] *= 0.1                                   # nothing taller than 0.8 m: no objects
    assert build_heightfield(pts, cols)["stats"]["shapes"]["objects"] == 0


def test_orthophoto_matches_a_known_ground(reconstruction, scene, tmp_path):
    """Build the orthophoto of the synthetic survey on the surface of its own sparse points."""
    import pycolmap

    from ziggurat_sfm.viewer.orthophoto import build_orthophoto

    _, _, work = reconstruction
    rec = pycolmap.Reconstruction(str(work / "sparse"))
    P = np.array([rec.points3D[i].xyz for i in rec.points3D])
    centre = np.median(P, 0)
    rng = np.random.default_rng(0)
    lo, hi = np.percentile(P, 2, 0) - centre, np.percentile(P, 98, 0) - centre
    xs, ys = rng.uniform(lo[0], hi[0], 120_000), rng.uniform(lo[1], hi[1], 120_000)
    # ground plane at the median height of the points; good enough to project the photos on
    pts = np.c_[xs, ys, np.zeros(len(xs))]
    f = build_orthophoto(rec, build_heightfield(pts, np.full((len(xs), 3), 128, np.uint8), shapes=False),
                         centre, scene["dir"], max_side=400)
    assert f is not None
    img, geo = f
    assert geo["photos"] >= 6 and geo["covered"] > 0.3
    assert img.shape == (geo["height"], geo["width"], 3) and img.max() > 20


def _look_at_camera(eye, target, f=800.0, size=(1000, 1000)):
    """Pinhole camera (world to camera rotation R and translation t, pixel projection) looking at target."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    zc = (target - eye) / np.linalg.norm(target - eye)
    xc = np.cross(zc, [0, 0, 1.0]); xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    t = -R @ eye

    def project(P):
        pc = P @ R.T + t
        return pc[:, 2], f * pc[:, 0] / pc[:, 2] + size[0] / 2, f * pc[:, 1] / pc[:, 2] + size[1] / 2

    return project


def test_occlusion_hides_the_ground_behind_a_tall_box():
    from ziggurat_sfm.viewer.orthophoto import _visible, _wall_points

    xs, ys = np.meshgrid(np.arange(-40, 40.01, 0.25), np.arange(-40, 40.01, 0.25))
    z = np.zeros_like(xs)
    box = (np.abs(xs) <= 5) & (np.abs(ys) <= 5)
    z[box] = 12.0
    P = np.stack([xs.ravel(), ys.ravel(), z.ravel()], 1)
    project = _look_at_camera([45, 0, 60], [0, 0, 0])               # oblique view from the east
    d, u, v = project(P)
    wr, wc, wdx, wdy, wz = _wall_points(z, np.ones(z.shape, bool), 0.25)
    assert len(wr) > 100                                            # the box walls became points
    W = np.stack([xs[wr, wc] + wdx * 0.25, ys[wr, wc] - wdy * 0.25, wz], 1)
    wd, wu, wv = project(W)
    kw = dict(shape=(1000, 1000))
    vis = _visible(d, u, v, np.r_[d, wd], np.r_[u, wu], np.r_[v, wv], **kw).reshape(xs.shape)
    shadow = (xs < -6) & (xs > -13) & (np.abs(ys) < 3)              # ground right behind the box
    assert not vis[shadow].any(), "ground hidden behind the box must not be visible"
    assert vis[(xs > 8) & (xs < 30) & (np.abs(ys) < 3)].all()        # ground in front of the box
    assert vis[box].all()                                           # the roof itself
    in_view = ((u >= 0) & (u < 1000) & (v >= 0) & (v < 1000)).reshape(xs.shape)
    assert vis[(np.abs(ys) > 15) & (xs < 0) & in_view].all()        # ground off to the side


def test_orthophoto_fills_enclosed_holes_from_the_photos(reconstruction, scene):
    import pycolmap

    from ziggurat_sfm.viewer.orthophoto import build_orthophoto

    _, _, work = reconstruction
    rec = pycolmap.Reconstruction(str(work / "sparse"))
    P = np.array([rec.points3D[i].xyz for i in rec.points3D])
    centre = np.median(P, 0)
    rng = np.random.default_rng(1)
    lo, hi = np.percentile(P, 2, 0) - centre, np.percentile(P, 98, 0) - centre
    xs, ys = rng.uniform(lo[0], hi[0], 150_000), rng.uniform(lo[1], hi[1], 150_000)
    mx, my = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    half = 0.08 * (hi[0] - lo[0])
    keep = ~((np.abs(xs - mx) < half) & (np.abs(ys - my) < half))   # a square hole in the middle
    pts = np.c_[xs[keep], ys[keep], np.zeros(keep.sum())]
    field = build_heightfield(pts, np.full((len(pts), 3), 128, np.uint8), shapes=False)
    reach = 4 * half
    filled = build_orthophoto(rec, field, centre, scene["dir"], max_side=400, hole_reach=reach)
    plain = build_orthophoto(rec, field, centre, scene["dir"], max_side=400, hole_reach=0.0, occlusion=False)
    assert filled is not None and plain is not None
    img, geo = filled
    c0 = int(geo["width"] * (mx - (geo["xmin"])) / (geo["width"] * geo["px"]))
    r0 = int((geo["ymax"] - my) / geo["px"])
    hw = int(half / geo["px"] * 0.6)
    hole = img[r0 - hw:r0 + hw, c0 - hw:c0 + hw]
    assert hole.size and hole.mean() > 20, "the hole must not be left black"
    assert geo["covered"] > plain[1]["covered"], "the hole counts as covered once it is filled"


def test_hole_reach_radius_is_capped_for_unscaled_models():
    from ziggurat_sfm.viewer.orthophoto import _reach_radius

    assert _reach_radius(15.0, 0.25) == 60                        # metric: unchanged
    assert _reach_radius(15.0, 0.02) == 64                        # arbitrary scale: capped, not 750
    assert _reach_radius(15.0, 1e-4) == 64
    assert _reach_radius(0.1, 1.0) == 1


def test_oblique_photo_with_sky_still_colours_the_ground():
    from ziggurat_sfm.viewer.orthophoto import _footprint

    C = np.array([0.0, 0.0, 10.0])
    args = (C, 0.0, np.zeros(3), -50.0, 50.0, 0.5, 200, 200)
    down = [np.array([x, y, -1.0]) for x in (-0.3, 0.3) for y in (-0.3, 0.3)]
    c0, c1, r0, r1 = _footprint(down, *args)
    assert 0 < c1 - c0 < 200                                       # nadir: a bounded footprint
    oblique = [np.array([1.0, y, -0.3 if y > 0 else 0.2]) for y in (-0.3, 0.3)] * 2
    assert _footprint(oblique, *args) == (0, 200, 0, 200)           # sky in view: whole raster
    assert _footprint([np.array([1.0, 0.0, 0.5])] * 4, *args) is None   # looks up: skipped


def test_side_on_models_open_on_the_dense_cloud(tmp_path):
    import json

    from ziggurat_sfm.viewer.export import OPEN_ON_DENSE, view_mode

    sparse = tmp_path / "sfm" / "sparse"
    sparse.mkdir(parents=True)
    assert view_mode(sparse) is None                               # no report: leave the defaults
    (tmp_path / "sfm" / "report.json").write_text(json.dumps({"view_mode": "upright"}))
    assert view_mode(sparse) == "upright"
    assert "l-surface" in OPEN_ON_DENSE and "l-dense" in OPEN_ON_DENSE


def test_corner_ray_survives_a_camera_model_that_cannot_invert_at_the_corner():
    from ziggurat_sfm.viewer.orthophoto import _corner_ray

    class Cam:
        class model:
            name = "RADIAL"
        params = [2000.0, 1000.0, 1500.0, 0.1, -0.15]

        def cam_from_img(self, c):
            return None                                           # what COLMAP returns at the corners

    ray = _corner_ray(Cam(), [0.0, 0.0])
    assert ray.shape == (3,) and ray[2] == 1.0 and ray[0] < 0 and ray[1] < 0


def test_infinite_point_errors_do_not_break_the_page_metadata():
    import json

    from ziggurat_sfm.viewer.export import clean_errors

    e = clean_errors([0.5, np.inf, 1e39, np.nan, -1.0])
    assert np.isfinite(e).all() and e.max() <= 1000.0 and e.min() >= 0.0
    json.dumps({"mean_error": float(e.mean())}, allow_nan=False)      # valid JSON


def test_camera_focal_reads_models_with_one_and_two_focal_lengths():
    import pycolmap
    from ziggurat_sfm.viewer.export import camera_focal
    radial = pycolmap.Camera(model="RADIAL", width=64, height=48, params=[50, 32, 24, 0, 0], camera_id=1)
    opencv = pycolmap.Camera(model="OPENCV", width=64, height=48,
                             params=[50, 52, 32, 24, 0, 0, 0, 0], camera_id=2)
    assert camera_focal(radial) == 50 and camera_focal(opencv) == 50
