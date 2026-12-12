"""The judge has to be tested before its verdicts mean anything."""
import copy
import pathlib
import sys

import numpy as np
import pycolmap
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import camera_sensitivity  # noqa: E402
import lidar_pose_check as judge  # noqa: E402

DOWN = np.diag([1.0, -1.0, -1.0])                # camera looking straight down


def _height(x, y):
    return 4.0 * np.sin(x / 9.0) * np.cos(y / 7.0)


def _scan(pose, seed, half_width=40.0, n=20000):
    """Scan of a bumpy ground, returned in the camera frame."""
    R, C = pose
    rng = np.random.default_rng(seed)
    x = C[0] + rng.uniform(-half_width, half_width, n)
    y = C[1] + rng.uniform(-half_width, half_width, n)
    world = np.c_[x, y, _height(x, y)]
    return judge.Scan((world - C) @ R.T)


def _two_cameras():
    turned = Rotation.from_euler("z", 180, degrees=True).as_matrix() @ DOWN
    return {"a": (DOWN, np.array([0.0, 0.0, 80.0])),
            "b": (turned, np.array([25.0, 10.0, 80.0]))}


def test_right_poses_put_both_scans_on_one_surface():
    poses = _two_cameras()
    scans = {n: _scan(p, i) for i, (n, p) in enumerate(poses.items())}
    d = judge.pair_distance(scans["a"], scans["b"], poses["a"], poses["b"])
    assert d < 0.05


def test_tilt_error_is_seen_and_grows_with_its_size():
    poses = _two_cameras()
    scans = {n: _scan(p, i) for i, (n, p) in enumerate(poses.items())}
    d = []
    for degrees in (0.0, 0.5, 2.0):
        bad = judge.tilted(poses, degrees, depth=80.0)
        d.append(judge.pair_distance(scans["a"], scans["b"], bad["a"], bad["b"]))
    assert d[0] < d[1] < d[2]
    assert d[2] > 0.4


def test_tilted_cameras_still_look_at_the_same_point():
    poses = _two_cameras()
    bad = judge.tilted(poses, 3.0, depth=80.0)
    for name, (R, C) in poses.items():
        R2, C2 = bad[name]
        np.testing.assert_allclose(C2 + 80 * R2[2], C + 80 * R[2], atol=1e-9)
        assert np.degrees(np.arccos(np.clip(R2[2] @ R[2], -1, 1))) == pytest.approx(3.0)


def test_cameras_without_overlap_are_not_scored():
    a = (DOWN, np.array([0.0, 0.0, 80.0]))
    b = (DOWN, np.array([500.0, 0.0, 80.0]))
    assert judge.pair_distance(_scan(a, 0), _scan(b, 1), a, b) is None


def test_pairs_are_split_by_how_the_cameras_are_turned():
    poses = _two_cameras()
    poses["c"] = (DOWN, np.array([10.0, 0.0, 80.0]))
    poses["far"] = (DOWN, np.array([900.0, 0.0, 80.0]))
    pairs = {(a, b): turned for a, b, turned in judge.overlapping_pairs(poses)}
    assert pairs == {("a", "b"): True, ("a", "c"): False, ("b", "c"): True}


def test_standard_pairs_reach_across_flight_lines_and_are_capped():
    turned = Rotation.from_euler("z", 180, degrees=True).as_matrix() @ DOWN
    poses = {f"a{i}": (DOWN, np.array([4.0 * i, 0.0, 80.0])) for i in range(6)}
    poses |= {f"b{i}": (turned, np.array([4.0 * i, 70.0, 80.0])) for i in range(6)}
    scans = {n: _scan(p, k, n=3000) for k, (n, p) in enumerate(poses.items())}
    pairs, depth = judge.standard_pairs(poses, scans, sorted(poses), per_kind=10)
    assert depth == pytest.approx(80, abs=5)
    assert sum(t for _, _, t in pairs) == 10          # lines 70 m apart still pair
    assert sum(not t for _, _, t in pairs) == 10


def test_calibration_is_chosen_by_scene():
    R, _ = judge.calibration_for("HKisland01")
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-4)
    with pytest.raises(ValueError):
        judge.calibration_for("Elsewhere01")


@pytest.mark.parametrize("model,count", [("RADIAL", 5), ("OPENCV", 8)])
def test_variant_camera_is_stored_in_the_database(tmp_path, model, count):
    path = tmp_path / "database.db"
    with pycolmap.Database.open(path) as db:
        db.write_camera(pycolmap.Camera(model="SIMPLE_PINHOLE", width=640, height=480,
                                        params=[500.0, 320.0, 240.0]))
    camera_sensitivity.set_camera_model(path, model)
    with pycolmap.Database.open(path) as db:
        cam = db.read_all_cameras()[0]
    assert cam.model_name == model
    assert len(cam.params) == count
    assert list(cam.params[-count:][:1]) == [500.0]


def test_unknown_camera_model_is_rejected():
    with pytest.raises(ValueError):
        camera_sensitivity.initial_params("FISHEYE", 500.0, 640, 480)


def test_best_model_picks_the_largest_and_handles_nothing(tmp_path, reconstruction):
    assert judge.best_model(tmp_path / "missing") is None
    rec = reconstruction[0]
    small = copy.deepcopy(rec)
    for image_id in list(small.reg_image_ids())[:3]:
        small.deregister_frame(small.image(image_id).frame_id)
    (tmp_path / "0").mkdir()
    (tmp_path / "1").mkdir()
    small.write(tmp_path / "0")
    rec.write(tmp_path / "1")
    assert judge.best_model(tmp_path).num_reg_images() == rec.num_reg_images()
