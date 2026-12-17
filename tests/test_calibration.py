"""Self calibration: the optical centre of a real drone photo is rarely in the
middle of the image, and assuming that it is bends the whole model."""
import types

import cv2
import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import cli, mapping, metrics, pipeline, synthetic

W, H = 640, 480
K_OFF = np.array([[560.0, 0, W / 2 + 20], [0, 560.0, H / 2 + 12], [0, 0, 1]])


def _stub(rotations=(), K=None, size=(W, H)):
    """Just enough of a pycolmap.Reconstruction for the pure helpers."""
    def image(i):
        rot = types.SimpleNamespace(matrix=lambda: rotations[i])
        pose = types.SimpleNamespace(rotation=rot)
        return types.SimpleNamespace(cam_from_world=lambda: pose)

    camera = types.SimpleNamespace(calibration_matrix=lambda: K, width=size[0], height=size[1])
    return types.SimpleNamespace(reg_image_ids=lambda: range(len(rotations)), image=image,
                                 cameras={1: camera})


def test_tilt_spread():
    lean = np.deg2rad(10)
    tipped = np.array([[1, 0, 0], [0, np.cos(lean), -np.sin(lean)], [0, np.sin(lean), np.cos(lean)]])
    assert mapping.tilt_spread(_stub([np.eye(3)] * 4)) == pytest.approx(0.0, abs=1e-6)
    assert mapping.tilt_spread(_stub([np.eye(3), tipped])) == pytest.approx(5.0, abs=1e-6)


def test_known_focal_length_is_stored_in_the_database(tmp_path):
    path = tmp_path / "database.db"
    with pycolmap.Database.open(path) as db:
        db.write_camera(pycolmap.Camera(model="RADIAL", width=640, height=480,
                                        params=[700, 320, 240, 0, 0]))
    mapping.set_focal_length(path, 560.0)
    with pycolmap.Database.open(path) as db:
        cam = db.read_all_cameras()[0]
    assert cam.params[0] == 560 and cam.has_prior_focal_length
    assert list(cam.params[1:3]) == [320, 240]


def test_focal_from_field_of_view(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((480, 640), np.uint8))
    assert cli.focal_from_hfov(tmp_path / "a.png", 90) == pytest.approx(320)
    with pytest.raises(ValueError):
        cli.focal_from_hfov(tmp_path / "a.png", 200)


def test_heading_spread_single_line_is_zero():
    assert mapping.heading_spread(_stub([np.eye(3)] * 6)) == pytest.approx(0.0)


def test_heading_spread_opposing_lines_is_high():
    turned = np.diag([-1.0, -1.0, 1.0])          # 180 degrees of yaw
    assert mapping.heading_spread(_stub([np.eye(3)] * 3 + [turned] * 3)) == pytest.approx(1.0)


@pytest.mark.parametrize("focal, cx, cy, ok", [
    (560, 340, 252, True),
    (560, 420, 252, False),      # centre ran off sideways
    (560, 340, 320, False),      # centre ran off vertically
    (100, 340, 252, False),      # focal length collapsed
    (3000, 340, 252, False),     # focal length exploded
])
def test_plausible_intrinsics(focal, cx, cy, ok):
    K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.0]])
    assert mapping.plausible_intrinsics(_stub(K=K)) is ok


@pytest.fixture(scope="module")
def offset_scene(tmp_path_factory):
    """Images with an off centre optical axis, flown back and forth."""
    root = tmp_path_factory.mktemp("offset")
    (root / "images").mkdir()
    faces = synthetic.make_scene(seed=2)
    rng = np.random.default_rng(3)
    names, poses, priors = [], {}, {}
    flight = synthetic.lawnmower(rows=3, cols=6, turn_around=True)
    for i, (R, C) in enumerate(flight):
        name = f"img_{i:03d}.png"
        cv2.imwrite(str(root / "images" / name), synthetic.render(faces, K_OFF, R, C, W, H)[0])
        names.append(name)
        poses[name] = (R, C)
        priors[name] = C + rng.normal(0, [0.5, 0.5, 1.0])
    return root, names, poses, priors


def _run(offset_scene, tmp_path, **changes):
    root, names, poses, priors = offset_scene
    cfg = pipeline.Config(exhaustive_below=0, spatial_neighbors=5, sequential_window=3,
                          gps_sigma=(0.5, 1.0), **changes)
    rec, report = pipeline.reconstruct(root / "images", names, tmp_path, priors=priors,
                                       cfg=cfg, cache=root / "cache")
    return rec, report, metrics.evaluate_poses(mapping.camera_poses(rec), poses)


@pytest.mark.slow
def test_self_calibration_finds_the_optical_centre(offset_scene, tmp_path):
    rec, report, score = _run(offset_scene, tmp_path / "solved")
    _, cx, cy = mapping.intrinsics(rec)
    assert report["principal_point_refined"]
    assert cx == pytest.approx(K_OFF[0, 2], abs=5)
    assert cy == pytest.approx(K_OFF[1, 2], abs=5)
    assert score["median_rot_deg"] < 0.5

    fixed_rec, fixed_report, fixed = _run(offset_scene, tmp_path / "fixed",
                                          self_calibrate=False)
    assert not fixed_report["principal_point_refined"]
    assert mapping.intrinsics(fixed_rec)[1] == pytest.approx(W / 2)
    assert fixed["median_rot_deg"] > 2 * score["median_rot_deg"]


@pytest.mark.slow
def test_centre_stays_fixed_when_headings_do_not_vary(reconstruction):
    """The shared scene is flown with a fixed heading, so the optical centre is
    not observable and must be left in the middle of the image."""
    rec, report, _ = reconstruction
    assert not report["principal_point_refined"]
    assert mapping.intrinsics(rec)[1:] == pytest.approx([W / 2, H / 2])


@pytest.mark.slow
@pytest.mark.parametrize("known", [True, False])
def test_straight_down_flight_needs_the_focal_length(tmp_path, known):
    """With every camera exactly vertical over mostly flat ground, images fit
    any focal length. The pipeline must use the given one, or say that it cannot."""
    (tmp_path / "images").mkdir()
    faces = synthetic.make_scene(seed=2)
    names, priors, poses = [], {}, {}
    for i, (R, C) in enumerate(synthetic.lawnmower(rows=3, cols=6, tilt=0.0, turn_around=True)):
        name = f"img_{i:03d}.png"
        cv2.imwrite(str(tmp_path / "images" / name),
                    synthetic.render(faces, K_OFF, R, C, W, H)[0])
        names.append(name)
        priors[name], poses[name] = C, (R, C)
    cfg = pipeline.Config(exhaustive_below=30, gps_sigma=(0.5, 1.0),
                          focal_px=560.0 if known else None)
    rec, report = pipeline.reconstruct(tmp_path / "images", names, tmp_path / "work",
                                       priors=priors, cfg=cfg)
    assert report["tilt_spread_deg"] < 1.5
    if known:
        assert mapping.intrinsics(rec)[0] == pytest.approx(560.0)
        heights = np.array([p.xyz[2] for p in rec.points3D.values()])
        assert abs(np.median(heights)) < 1.0          # the ground is at z = 0
        assert not report["warnings"]
    else:
        assert "focal length cannot be recovered" in report["warnings"][0]
