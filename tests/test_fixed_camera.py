"""Holding a known calibration, and the depth check that shows why it matters."""
import json
import pathlib
import sys
import types

import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import cli, features, mapping, metrics, pipeline

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import lidar_pose_check as judge  # noqa: E402

TRUE_CAMERA = (560.0, 320.0, 240.0, 0.0, 0.0)          # RADIAL: f, cx, cy, k1, k2


def test_camera_file_round_trip(reconstruction, scene):
    rec, _, work = reconstruction
    model, params = pipeline.load_camera(work / "camera.json",
                                         scene["dir"] / scene["names"][0])
    assert model == "RADIAL"
    np.testing.assert_allclose(params, next(iter(rec.cameras.values())).params)


def test_camera_file_for_another_resolution_is_refused(tmp_path, scene):
    path = tmp_path / "camera.json"
    path.write_text(json.dumps({"model": "RADIAL", "width": 1280, "height": 960,
                                "params": list(TRUE_CAMERA)}))
    with pytest.raises(ValueError, match="1280x960"):
        pipeline.load_camera(path, scene["dir"] / scene["names"][0])
    code = cli.main([str(scene["dir"]), "--out", str(tmp_path / "out"),
                     "--camera", str(path)])
    assert code == 2


def test_wrong_number_of_parameters_is_refused(tmp_path, scene):
    db = tmp_path / "database.db"
    features.extract_sift(db, scene["dir"], scene["names"][:2], "RADIAL", 640)
    with pytest.raises(ValueError, match="takes 5"):
        mapping.set_camera_params(db, (560.0, 320.0, 240.0))


def test_global_mapper_cannot_hold_a_camera(tmp_path, scene):
    cfg = pipeline.Config(mapper="global", camera_params=TRUE_CAMERA)
    with pytest.raises(ValueError, match="incremental"):
        pipeline.reconstruct(scene["dir"], scene["names"], tmp_path, cfg=cfg)


@pytest.mark.slow
def test_known_camera_is_left_alone_and_poses_stay_accurate(tmp_path, scene):
    cfg = pipeline.Config(exhaustive_below=0, spatial_neighbors=5, sequential_window=3,
                          gps_sigma=(0.5, 1.0), camera_params=TRUE_CAMERA)
    rec, report = pipeline.reconstruct(scene["dir"], scene["names"], tmp_path,
                                       priors=scene["priors"], cfg=cfg)
    np.testing.assert_array_equal(next(iter(rec.cameras.values())).params, TRUE_CAMERA)
    assert report["registered"] == len(scene["names"])
    assert not report["principal_point_refined"]
    # Relative poses: the absolute attitude follows the noisy GPS of this small
    # block (over a degree of tilt), with or without a fixed camera.
    scores = metrics.evaluate_poses(mapping.camera_poses(rec), scene["poses"])
    assert scores["median_rot_deg"] < 0.1
    assert scores["auc@5"] > 90


def _rendered_scans(scene, step=4):
    """The exact surfaces the synthetic images show, as if a laser had seen them."""
    K, scans = scene["K"], {}
    for name, depth in scene["depths"].items():
        v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
        z = depth[v, u]
        points = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z,
                           (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)[z > 0]
        scans[name] = types.SimpleNamespace(points=points)
    return scans


def test_depth_ratio_reads_one_on_true_surfaces_and_sees_a_scale_error(reconstruction, scene):
    rec = reconstruction[0]
    scans = _rendered_scans(scene)
    ratio = judge.depth_ratio(rec, scans)
    assert ratio == pytest.approx(1.0, abs=0.03)
    shrunk = {n: types.SimpleNamespace(points=s.points / 1.05) for n, s in scans.items()}
    assert judge.depth_ratio(rec, shrunk) == pytest.approx(1.05 * ratio, rel=0.01)
    assert judge.depth_ratio(rec, {}) is None
