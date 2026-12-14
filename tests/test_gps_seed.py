"""The simulated consumer GPS: seed changes the error draw, nothing else."""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import run_benchmark as rb  # noqa: E402


def _flight(tmp_path, n=40):
    t0 = 1658137000.0
    ref, rows = [], ["scenename,headerstamp,lat,lon,alt"]
    for k in range(n * 5):                                   # 5 Hz RTK track
        t = t0 + k * 0.2
        rows.append(f"X,{t:.3f},{39.9 + k * 1e-6:.9f},{44.8:.6f},1000.0")
    for k in range(n):
        T = np.eye(4); T[:3, 3] = [k * 1.0, 0, 100]
        ref.append({"OriginalImageName": f"{t0 + k + 0.5:.3f}.jpg", "T4x4": T.tolist()})
    (tmp_path / "reference.json").write_text(json.dumps(ref))
    (tmp_path / "rtk.csv").write_text("\n".join(rows) + "\n")
    return tmp_path


def test_same_seed_same_gps_different_seed_different_gps(tmp_path):
    d = _flight(tmp_path)
    a, b, c = (rb.load_scene(d, s) for s in (0, 0, 1))
    names = a[1]
    assert all(np.array_equal(a[3][n], b[3][n]) for n in names)
    diff = np.array([np.linalg.norm(a[3][n] - c[3][n]) for n in names])
    assert np.all(diff > 0) and np.median(diff) > 0.5          # metres, consumer grade


def test_seed_does_not_touch_truth_or_reference(tmp_path):
    d = _flight(tmp_path)
    a, c = rb.load_scene(d, 0), rb.load_scene(d, 7)
    for n in a[1]:
        np.testing.assert_array_equal(a[4][n], c[4][n])          # RTK truth
        np.testing.assert_array_equal(a[2][n][1], c[2][n][1])    # reference poses


def test_gps_error_has_the_stated_size(tmp_path):
    d = _flight(tmp_path, n=40)
    errs = []
    for seed in range(30):
        _, names, _, gps, truth = rb.load_scene(d, seed)
        errs += [gps[n] - truth[n] for n in names]
    sd = np.std(errs, axis=0)
    assert 1.0 < sd[0] < 2.0 and 1.0 < sd[1] < 2.0 and 2.0 < sd[2] < 4.0
