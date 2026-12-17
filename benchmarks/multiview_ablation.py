"""What does multiview subpixel refinement change? Same starting model for all.

    python benchmarks/run_benchmark.py data/AMtown01 --out runs/AMtown01 --methods ziggurat_sfm
    python benchmarks/multiview_ablation.py data/AMtown01 runs/AMtown01

Every variant gets the same extra final adjustment, so differences come from
the observations. The *_fixed_camera variants start from the adjust_only result
(run that variant first) and do not let the camera change. Scored
against the reference poses and against the laser scans (lidar_pose_check.py).
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pycolmap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import lidar_pose_check as judge  # noqa: E402
from ziggurat_sfm import mapping, multiview  # noqa: E402
from run_benchmark import load_scene, score  # noqa: E402

VARIANTS = {
    "adjust_only": None,                                  # control
    "refine_existing": {"max_track": 0},
    "extend": {"consensus": False},
    "extend_consensus": {"consensus": True},
    # Same two runs with the whole camera (focal length, principal point,
    # distortion) held at the adjust_only solution. This separates "the new
    # observations are worse" from "the new observations moved the camera".
    "control_fixed_camera": None,
    "extend_fixed_camera": {"consensus": False},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("run", type=pathlib.Path, help="output folder of run_benchmark.py")
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = ap.parse_args()
    image_dir, _, reference, gps, truth = load_scene(args.data)
    base = args.run / "ziggurat_sfm"
    out_dir = args.run / "multiview"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    names = sorted(reference)
    scans = judge.load_scans(args.data, names)
    pairs, _ = judge.standard_pairs(reference, scans, names)

    for name in args.variants:
        options = VARIANTS[name]
        start = time.time()
        fixed = name.endswith("_fixed_camera")
        rec = pycolmap.Reconstruction(str(out_dir / "adjust_only" / "final" if fixed
                                          else base / "sparse"))
        stats = multiview.extend_tracks(rec, image_dir, **options) if options is not None else {}
        rec, _ = mapping.refine(rec, base / "database.db", image_dir, out_dir / name,
                                priors=gps, rounds=2, retriangulate=False,
                                refine_principal_point=not fixed,
                                refine_focal_length=not fixed,
                                refine_extra_params=not fixed)
        row = score(rec, reference, truth, time.time() - start)
        row.update(stats)
        row["track_length"] = rec.compute_mean_track_length()
        row["params"] = np.round(next(iter(rec.cameras.values())).params, 4).tolist()
        row["lidar"] = judge.check(scans, mapping.camera_poses(rec), pairs)
        (out_dir / name / "final").mkdir(parents=True, exist_ok=True)
        rec.write(out_dir / name / "final")
        results[name] = row
        results_path.write_text(json.dumps(results, indent=2))
        print("ROW", name, {k: (round(v, 3) if isinstance(v, float) else v)
                            for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
