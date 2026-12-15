import base64
import json
import re

import numpy as np
import pytest

from aerosfm import products
from aerosfm.viewer import export
from aerosfm.viewer.__main__ import find_inputs, main


def _split(html_path):
    html = html_path.read_text(encoding="utf-8")
    meta = json.loads(re.search(r'id="meta">(.*?)</script>', html, re.S).group(1))
    blob = base64.b64decode(re.search(r'id="blob">(.*?)</script>', html, re.S).group(1))
    return html, meta, blob


def _array(meta, blob, name, dtype):
    start, length = meta["blob"][name]
    return np.frombuffer(blob, dtype=dtype, count=length // np.dtype(dtype).itemsize, offset=start)


def test_ply_round_trip_and_subsampling(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(500, 3)) * 100 + 1e5
    cols = rng.integers(0, 255, (500, 3)).astype(np.uint8)
    products.write_ply(tmp_path / "a.ply", pts, cols)
    got, got_cols, total = export.read_ply(tmp_path / "a.ply")
    assert total == 500 and np.allclose(got, pts) and (got_cols == cols).all()
    few, few_cols, total = export.read_ply(tmp_path / "a.ply", max_points=100)
    assert len(few) == len(few_cols) == 100 and total == 500
    assert np.isin(few[:, 0], pts[:, 0]).all()


def test_ply_errors_are_clear(tmp_path):
    (tmp_path / "x.ply").write_bytes(b"not a ply")
    with pytest.raises(ValueError, match="not a PLY"):
        export.read_ply(tmp_path / "x.ply")
    (tmp_path / "ascii.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\n"
                                         b"property float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n")
    with pytest.raises(ValueError, match="binary_little_endian"):
        export.read_ply(tmp_path / "ascii.ply")


def test_scene_matches_the_reconstruction(reconstruction, scene, tmp_path):
    rec, _, work = reconstruction
    dense = tmp_path / "dense.ply"
    pts = np.random.default_rng(1).uniform(-5, 5, (300, 3)) + [0, 0, 20]
    products.write_ply(dense, pts, np.full((300, 3), 90, np.uint8))
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", images_dir=scene["dir"],
                              dense_ply=dense, max_dense=200, title="synthetic")
    html, meta, blob = _split(out)
    n = rec.num_points3D()
    assert meta["sparse_count"] == n and meta["dense_count"] == 200 and meta["dense_total"] == 300
    assert len(meta["cameras"]) == rec.num_images() and meta["title"] == "synthetic"
    # positions are stored relative to the centre; adding it back gives the model's points
    xyz = _array(meta, blob, "sparse_xyz", np.float32).reshape(-1, 3).astype(np.float64) + meta["origin"]
    truth = np.array([p.xyz for _, p in sorted(rec.points3D.items())])
    assert np.abs(xyz - truth).max() < 1e-3
    assert len(_array(meta, blob, "sparse_rgb", np.uint8)) == 3 * n
    assert abs(meta["mean_error"] - np.mean([p.error for p in rec.points3D.values()])) < 1e-4
    assert "THREE" in html or "WebGLRenderer" in html           # the viewer code is inside the file


def test_cameras_keypoints_and_thumbnails(reconstruction, scene, tmp_path):
    rec, _, work = reconstruction
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", images_dir=scene["dir"],
                              max_unmatched=50)
    _, meta, blob = _split(out)
    by_name = {im.name: im for im in rec.images.values()}
    for cam in meta["cameras"]:
        im = by_name[cam["name"]]
        tri = sum(p.has_point3D() for p in im.points2D)
        assert cam["triangulated"] == tri and cam["keypoints"] == len(im.points2D)
        assert cam["shown"] == tri + min(50, len(im.points2D) - tri)
        pid = _array(meta, blob, cam["pid"], np.uint32)
        assert len(pid) == tri and (pid < meta["sparse_count"]).all()
        assert len(_array(meta, blob, cam["kp"], np.uint16)) == 2 * cam["shown"]
        start, length = meta["blob"][cam["thumb"]]
        assert blob[start:start + 2] == b"\xff\xd8"             # a JPEG
        # world from camera: the rotation is orthonormal and the centre matches COLMAP
        rot = np.array(cam["rot"]).reshape(3, 3)
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
        pose = im.cam_from_world()
        centre = -np.asarray(pose.rotation.matrix()).T @ np.asarray(pose.translation)
        assert np.allclose(np.array(cam["centre"]) + meta["origin"], centre, atol=1e-3)


def test_triangulated_keypoints_point_at_the_right_3d_points(reconstruction, scene, tmp_path):
    rec, _, work = reconstruction
    out = export.write_viewer(tmp_path / "v.html", work / "sparse")
    _, meta, blob = _split(out)
    ids = sorted(rec.points3D.keys())
    cam = meta["cameras"][0]
    im = next(i for i in rec.images.values() if i.name == cam["name"])
    kp = _array(meta, blob, cam["kp"], np.uint16).reshape(-1, 2)
    pid = _array(meta, blob, cam["pid"], np.uint32)
    expected = [ids.index(p.point3D_id) for p in im.points2D if p.has_point3D()]
    assert list(pid) == expected
    first = next(p for p in im.points2D if p.has_point3D())
    assert np.abs(kp[0] - first.xy).max() <= 0.5 + 1e-6


def test_viewer_without_photos_or_dense_is_small_and_valid(reconstruction, tmp_path):
    _, _, work = reconstruction
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", max_unmatched=0)
    _, meta, _ = _split(out)
    assert meta["dense_count"] == 0 and all("thumb" not in c for c in meta["cameras"])
    # about 21 bytes per point, 5 per keypoint, plus 4 per point id, base64 adds a third
    payload = 21 * meta["sparse_count"] + 9 * sum(c["triangulated"] for c in meta["cameras"])
    assert out.stat().st_size < 1_000_000 + payload * 4 / 3 * 1.1


def test_an_empty_model_is_refused(tmp_path):
    import pycolmap

    pycolmap.Reconstruction().write(str(tmp_path))
    with pytest.raises(ValueError, match="no registered images"):
        export.build_scene(tmp_path)


def test_command_finds_a_result_folder_and_writes_the_page(reconstruction, scene, tmp_path):
    import shutil

    _, _, work = reconstruction
    run = tmp_path / "run"
    shutil.copytree(work / "sparse", run / "sfm" / "sparse")
    (run / "inputs.json").write_text(json.dumps({"image_dir": str(scene["dir"])}))
    sparse, dense, images = find_inputs(run)
    assert sparse == run / "sfm" / "sparse" and dense is None and images == scene["dir"]
    assert find_inputs(run / "sfm" / "sparse")[0] == run / "sfm" / "sparse"
    assert main([str(run), "--no-open"]) == 0
    assert (run / "viewer.html").exists()
    assert main([str(tmp_path / "nothing"), "--no-open"]) == 2


def test_the_js_bundle_is_present_and_has_no_remote_loads():
    from aerosfm.viewer import export as e

    js = (e._HERE / "viewer.js").read_text(encoding="utf-8")
    assert len(js) > 100_000 and "sparse_xyz" in js
    assert not re.search(r"""(src|href)\s*=\s*["']https?://""", (e._HERE / "template.html").read_text())


def test_page_runs_in_a_real_browser_without_errors(reconstruction, scene, tmp_path):
    import shutil

    sync_api = pytest.importorskip("playwright.sync_api")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        pytest.skip("no Chrome or Chromium installed")
    _, _, work = reconstruction
    dense = tmp_path / "dense.ply"
    products.write_ply(dense, np.random.default_rng(2).uniform(-5, 5, (500, 3)), np.full((500, 3), 120, np.uint8))
    out = export.write_viewer(tmp_path / "v.html", work / "sparse", images_dir=scene["dir"], dense_ply=dense)
    errors = []
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chrome, args=[
            "--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1200, "height": 800})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(out.as_uri())
        page.wait_for_function("window.__viewer !== undefined", timeout=20000)
        assert page.evaluate("document.querySelectorAll('.item').length") == len(scene["names"])
        page.evaluate("window.__viewer.select(2)")
        page.wait_for_timeout(500)
        assert page.evaluate("window.__viewer.state().selected") == 2
        assert page.is_visible("#right") and "image 3 of" in page.inner_text("#r-sub")
        page.keyboard.press("ArrowRight")
        assert page.evaluate("window.__viewer.state().selected") == 3
        page.keyboard.press("Escape")
        assert not page.is_visible("#right")
        page.evaluate("document.getElementById('l-sparse').click()")      # sparse SIFT points off
        page.evaluate("document.getElementById('l-sparse').click()")      # and on again
        assert page.evaluate("window.__viewer.scene.children.some(o => o.isPoints && o.visible)")
        browser.close()
    assert errors == []
