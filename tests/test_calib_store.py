"""Calibration store: what gets remembered, what gets reused, and when not."""
import json
import types

import numpy as np
import pytest
from PIL import Image

from ziggurat_sfm import calib_store, cli, pipeline

CAM = {"model": "RADIAL", "width": 640, "height": 480, "params": [700.0, 320.0, 240.0, 0.01, 0.0]}


def _jpeg(path, exif=None, size=(640, 480)):
    im = Image.new("RGB", size)
    if exif:
        e = Image.Exif()
        for tag, value in exif.items():
            e[tag] = value
        im.save(path, exif=e)
    else:
        im.save(path)
    return path


def test_key_from_exif_includes_size(tmp_path):
    p = _jpeg(tmp_path / "a.jpg", {0x010F: "DJI", 0x0110: "FC3582"})
    assert calib_store.camera_key(p) == "DJI|FC3582|-|640x480"


def test_no_exif_needs_a_camera_id(tmp_path):
    p = _jpeg(tmp_path / "a.jpg")
    assert calib_store.camera_key(p) is None
    assert calib_store.camera_key(p, "drone-1") == "drone-1|640x480"


def test_same_camera_at_another_resolution_is_another_key(tmp_path):
    a = _jpeg(tmp_path / "a.jpg", {0x010F: "DJI", 0x0110: "M3"})
    b = _jpeg(tmp_path / "b.jpg", {0x010F: "DJI", 0x0110: "M3"}, size=(320, 240))
    assert calib_store.camera_key(a) != calib_store.camera_key(b)


def test_remember_only_well_fixed_focal(tmp_path):
    store = tmp_path / "s.json"
    assert not calib_store.remember(store, "k", CAM, 0.08, 0.05, "weak")
    assert not store.exists()
    assert calib_store.remember(store, "k", CAM, 0.02, 0.05, "good")
    assert calib_store.lookup(store, "k")["source"] == "good"


def test_better_calibration_replaces_and_worse_does_not(tmp_path):
    store = tmp_path / "s.json"
    calib_store.remember(store, "k", CAM, 0.03, 0.05, "first")
    assert not calib_store.remember(store, "k", CAM, 0.04, 0.05, "worse")
    assert calib_store.remember(store, "k", CAM, 0.01, 0.05, "better")
    assert calib_store.lookup(store, "k")["source"] == "better"


def test_missing_key_or_sigma_stores_nothing(tmp_path):
    store = tmp_path / "s.json"
    assert not calib_store.remember(store, None, CAM, 0.01, 0.05, "x")
    assert not calib_store.remember(store, "k", CAM, None, 0.05, "x")
    assert calib_store.lookup(store, None) is None and calib_store.lookup(store, "k") is None


def test_corrupt_store_is_refused(tmp_path):
    store = tmp_path / "s.json"
    store.write_text(json.dumps([1, 2]))
    with pytest.raises(ValueError):
        calib_store.lookup(store, "k")


# reconstruct_with_store, with the expensive reconstruct replaced ---------------

def _fake_rec(focal):
    cam = types.SimpleNamespace(model=types.SimpleNamespace(name="RADIAL"), width=640, height=480,
                                params=np.array([focal, 320.0, 240.0, 0.0, 0.0]))
    return types.SimpleNamespace(cameras={1: cam})


def _fake_reconstruct(calls, weak_unless_fixed=True):
    def run(image_dir, names, work, priors, cfg, cache, log):
        calls.append(cfg.camera_params)
        work.mkdir(parents=True, exist_ok=True)
        fixed = cfg.camera_params is not None
        weak = weak_unless_fixed and not fixed
        report = {"focal_uncertainty_pct": 0.15 if weak else 0.01, "reprojection_px": 0.7,
                  "registered": 80,
                  "warnings": ["Weak focal length: ..."] if weak else []}
        return _fake_rec(cfg.camera_params[0] if fixed else 1465.0), report
    return run


def test_weak_flight_reuses_the_stored_calibration(tmp_path, monkeypatch):
    store = tmp_path / "s.json"
    good = dict(CAM, params=[1440.0, 320.0, 240.0, 0.0, 0.0])
    calib_store.remember(store, "cam|640x480", good, 0.01, 0.05, "HKisland01")
    calls = []
    monkeypatch.setattr(pipeline, "reconstruct", _fake_reconstruct(calls))
    rec, report = pipeline.reconstruct_with_store(tmp_path, ["a"], tmp_path / "w", store,
                                                  "cam|640x480", log=lambda *a: None)
    assert calls[0] is None and calls[1] == tuple(good["params"])
    assert rec.cameras[1].params[0] == 1440.0
    assert report["calibration_reused"]["source"] == "HKisland01"
    assert report["self_calibrated"]["focal_px"] == 1465.0
    assert (tmp_path / "w" / "calibrated" / "report.json").exists()


def test_weak_flight_with_empty_store_keeps_its_own_result(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "reconstruct", _fake_reconstruct(calls))
    rec, report = pipeline.reconstruct_with_store(tmp_path, ["a"], tmp_path / "w",
                                                  tmp_path / "s.json", "k", log=lambda *a: None)
    assert len(calls) == 1 and "calibration_reused" not in report


def test_good_flight_fills_the_store_and_runs_once(tmp_path, monkeypatch):
    calls, store = [], tmp_path / "s.json"
    monkeypatch.setattr(pipeline, "reconstruct", _fake_reconstruct(calls, weak_unless_fixed=False))
    pipeline.reconstruct_with_store(tmp_path, ["a"], tmp_path / "w", store, "k",
                                    source="flight A", log=lambda *a: None)
    assert len(calls) == 1 and calib_store.lookup(store, "k")["source"] == "flight A"


def test_unidentified_camera_never_touches_the_store(tmp_path, monkeypatch):
    calls, store = [], tmp_path / "s.json"
    monkeypatch.setattr(pipeline, "reconstruct", _fake_reconstruct(calls, weak_unless_fixed=False))
    pipeline.reconstruct_with_store(tmp_path, ["a"], tmp_path / "w", store, None,
                                    log=lambda *a: None)
    assert len(calls) == 1 and not store.exists()


def test_global_mapper_does_not_reuse(tmp_path, monkeypatch):
    store = tmp_path / "s.json"
    calib_store.remember(store, "k", CAM, 0.01, 0.05, "x")
    calls = []
    monkeypatch.setattr(pipeline, "reconstruct", _fake_reconstruct(calls))
    _, report = pipeline.reconstruct_with_store(tmp_path, ["a"], tmp_path / "w", store, "k",
                                                cfg=pipeline.Config(mapper="global"),
                                                log=lambda *a: None)
    assert len(calls) == 1 and "calibration_reused" not in report


def test_command_line_store_options():
    a = cli.build_parser().parse_args(["in", "--out", "o", "--calib-store", "s.json",
                                       "--camera-id", "drone-1"])
    assert str(a.calib_store) == "s.json" and a.camera_id == "drone-1"
