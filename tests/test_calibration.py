"""Self calibration: the optical centre of a real drone photo is rarely in the
middle of the image, and assuming that it is bends the whole model."""
import types

import cv2
import numpy as np
import pytest

from aerosfm import mapping, metrics, pipeline, synthetic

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
