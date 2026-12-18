import copy

import numpy as np
import pytest

from ziggurat_sfm import mapping, metrics, pairs, pipeline, subpixel

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_sequential_and_spatial_pairs():
    assert pairs.sequential_pairs(4, 2) == {(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)}
    # Two flight lines 20 m apart, flown in opposite directions.
    pos = np.array([[x, 0, 50] for x in range(0, 100, 10)] +
                   [[x, 20, 50] for x in range(90, -10, -10)], float)
    loops = pairs.spatial_pairs(pos, k=3, exclude_window=3)
    assert (0, 19) in loops and (5, 14) in loops        # directly across lines
    assert all(j - i > 3 for i, j in loops)


def test_spatial_pairs_tolerate_missing_gps():
    pos = np.array([[0, 0, 0], [np.nan] * 3, [1, 0, 0], [50, 0, 0]], float)
    assert all(1 not in p for p in pairs.spatial_pairs(pos, k=2, exclude_window=0))


def test_retrieval_finds_the_twin():
    # Images share a visual vocabulary. A place is its own mix of words, each
    # seen with a place specific variation. Twins are two photos of one place.
    rng = np.random.default_rng(0)
    words = rng.normal(size=(32, 16))
    desc = []
    for _ in range(5):
        used = rng.choice(32, 12, replace=False)
        seen = words[used] + rng.normal(0, 0.4, (12, 16))
        for _twin in range(2):
            d = seen[rng.integers(0, 12, 300)] + rng.normal(0, 0.05, (300, 16))
            desc.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    found = pairs.retrieval_pairs(pairs.vlad_descriptors(desc, clusters=16), k=1)
    assert {(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)} <= found


@pytest.mark.slow
def test_reconstruction_matches_ground_truth(scene, reconstruction):
    rec, report, _ = reconstruction
    res = metrics.evaluate_poses(mapping.camera_poses(rec), scene["poses"])
    assert res["registered"] == len(scene["names"])
    assert res["auc@5"] > 90
    assert res["ate_rmse"] < 0.25                     # meters, at 50 m altitude
    assert report["reprojection_px"] < 1.0


@pytest.mark.slow
def test_model_is_georeferenced_in_gps_frame(scene, reconstruction):
    rec, report, _ = reconstruction
    assert report["georeferenced"]
    est = mapping.camera_poses(rec)
    err = [np.linalg.norm(est[n][1] - scene["poses"][n][1]) for n in est]
    assert np.median(err) < 1.0                       # no alignment applied


@pytest.mark.slow
def test_outputs_written(reconstruction):
    _, _, work = reconstruction
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        assert (work / "sparse" / name).exists()
    assert (work / "report.json").exists()


@pytest.mark.slow
def test_subpixel_alignment_tightens_the_model(scene, reconstruction):
    rec, _, work = reconstruction
    polished = copy.deepcopy(rec)
    moved, tried = subpixel.refine_tracks(polished, scene["dir"])
    assert moved > 0.5 * tried > 0
    mapping.bundle_adjust(polished, work / "database.db", True)
    res = metrics.evaluate_poses(mapping.camera_poses(polished), scene["poses"])
    assert res["auc@5"] > 90


@pytest.mark.slow
def test_global_mapper_also_works(scene, tmp_path):
    cfg = pipeline.Config(mapper="global", exhaustive_below=0, spatial_neighbors=5,
                          sequential_window=3, gps_sigma=(0.5, 1.0))
    rec, report = pipeline.reconstruct(scene["dir"], scene["names"], tmp_path,
                                       priors=scene["priors"], cfg=cfg)
    res = metrics.evaluate_poses(mapping.camera_poses(rec), scene["poses"])
    assert res["registered"] == len(scene["names"]) and res["auc@5"] > 80
    assert report["mapper"] == "global"


def test_unknown_mapper_is_rejected(scene, tmp_path):
    with pytest.raises(ValueError, match="unknown mapper"):
        pipeline._map(tmp_path / "database.db", scene["dir"], tmp_path,
                      pipeline.Config(mapper="magic"), print)


def _auto_calls(monkeypatch, priors, fail_global=False, camera_params=None):
    calls, original = [], pipeline.reconstruct

    def fake(image_dir, names, work_dir, priors=None, cfg=None, cache=None, log=print):
        if cfg.mapper == "auto":
            return original(image_dir, names, work_dir, priors, cfg, cache, log)
        calls.append(cfg.mapper)
        if cfg.mapper == "global" and fail_global:
            raise RuntimeError("reconstruction failed: no model could be built")
        return "rec", {}

    monkeypatch.setattr(pipeline, "reconstruct", fake)
    cfg = pipeline.Config(mapper="auto", camera_params=camera_params)
    pipeline.reconstruct(".", ["a"], ".", priors, cfg, None, lambda *_: None)
    return calls


def test_auto_mapper_is_global_without_gps(monkeypatch):
    assert _auto_calls(monkeypatch, {}) == ["global"]


def test_auto_mapper_is_incremental_with_gps_or_a_fixed_camera(monkeypatch):
    assert _auto_calls(monkeypatch, {"a": [0, 0, 0]}) == ["incremental"]
    assert _auto_calls(monkeypatch, {}, camera_params=(1.0, 0, 0, 0, 0)) == ["incremental"]


def test_auto_mapper_falls_back_to_incremental_when_global_fails(monkeypatch):
    assert _auto_calls(monkeypatch, {}, fail_global=True) == ["global", "incremental"]


def test_hfov_of_a_reconstruction_and_the_plausible_range():
    class Cam:
        width, params = 2000, [1000.0, 1000, 500, 0, 0]

    class Rec:
        cameras = {1: Cam()}

    assert abs(pipeline._hfov(Rec()) - 90.0) < 1e-9
    Cam.params = [111.0, 1000, 500, 0, 0]                  # the 170 degree lens a nadir clip produced
    assert not pipeline.MIN_HFOV <= pipeline._hfov(Rec()) <= pipeline.MAX_HFOV
    assert pipeline.MIN_HFOV <= pipeline.ASSUMED_HFOV <= pipeline.MAX_HFOV


def test_focal_to_hold_pins_a_drifted_or_implausible_focal_only():
    width = 2000
    f75 = width / 2 / np.tan(np.radians(75 / 2))
    assert pipeline._focal_to_hold(None, 111.0, width) == pytest.approx(f75)     # 170 degree lens
    assert pipeline._focal_to_hold(None, 1300.0, width) is None                  # a normal lens
    assert pipeline._focal_to_hold(1500.0, 1600.0, width) is None                # near the given one
    assert pipeline._focal_to_hold(1500.0, 111.0, width) == 1500.0               # far from it
