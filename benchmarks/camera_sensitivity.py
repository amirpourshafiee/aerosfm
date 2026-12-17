"""How much does the result depend on the lens model and on GPS quality?

    python benchmarks/run_benchmark.py data/AMtown01 --out runs/AMtown01 --methods ziggurat_sfm
    python benchmarks/camera_sensitivity.py data/AMtown01 runs/AMtown01

GPS below means Global Positioning System, RTK means Real Time Kinematic (survey
grade GPS). The features and matches of the Ziggurat SFM run are reused, so only the
camera model and the positions differ between variants. Each model is saved to
<run>/sensitivity/<variant>/final.

The rtk variants give the solver the survey grade flight log. The reference poses
very likely used the same log, so those runs are partly circular.
"""
import argparse
import json
import pathlib
import shutil
import sys
import time

import numpy as np
import pycolmap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ziggurat_sfm import mapping  # noqa: E402
from run_benchmark import load_scene, score  # noqa: E402

# name -> (COLMAP camera model, use RTK positions)
VARIANTS = {
    "radial": ("RADIAL", False),          # focal, centre, k1, k2
    "tangential": ("OPENCV", False),      # fx, fy, centre, k1, k2, p1, p2
    "radial_rtk": ("RADIAL", True),
    "tangential_rtk": ("OPENCV", True),
}
RTK_SIGMA = (0.03, 0.05)


def initial_params(model, focal, width, height):
    """Starting camera: centred optical axis, no distortion."""
    cx, cy = width / 2, height / 2
    if model == "RADIAL":
        return [focal, cx, cy, 0.0, 0.0]
    if model == "OPENCV":
        return [focal, focal, cx, cy, 0.0, 0.0, 0.0, 0.0]
    raise ValueError(f"unsupported camera model: {model}")


def set_camera_model(db_path, model):
    with pycolmap.Database.open(db_path) as db:
        for cam in db.read_all_cameras():
            params = initial_params(model, cam.params[0], cam.width, cam.height)
            cam.model = getattr(pycolmap.CameraModelId, model)
            cam.params = params
            cam.has_prior_focal_length = False
            db.update_camera(cam)


def _adjust(rec, priors):
    options = pycolmap.BundleAdjustmentOptions()
    options.print_summary = False
    options.refine_principal_point = True
    options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    options.ceres.solver_options.max_num_iterations = 50
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in rec.reg_image_ids():
        config.add_image(image_id)
    prior_options = pycolmap.PosePriorBundleAdjustmentOptions()
    prior_options.ceres.prior_position_loss_function_type = pycolmap.LossFunctionType.CAUCHY
    pycolmap.create_pose_prior_bundle_adjuster(options, prior_options, config, priors, rec).solve()
    rec.update_point_3d_errors()


def solve(base_db, image_dir, out, model, positions, rtk):
    """Incremental mapping plus a position anchored final adjustment.

    positions: name -> ENU used for georeferencing. With rtk they also replace
    the GPS priors in the database and are used during mapping."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    db = out / "database.db"
    shutil.copy(base_db, db)
    set_camera_model(db, model)
    if rtk:
        mapping.write_pose_priors(db, positions, RTK_SIGMA)
    options = pycolmap.IncrementalPipelineOptions()
    options.random_seed = 0
    options.ba_refine_principal_point = True
    options.use_prior_position = rtk
    options.use_robust_loss_on_prior_position = rtk
    rec = mapping._largest(pycolmap.incremental_mapping(db, image_dir, out / "map", options))
    if rec is None:
        return None
    mapping.georeference(rec, positions)
    with pycolmap.Database.open(db) as handle:
        priors = handle.read_all_pose_priors()
    for _ in range(2):
        _adjust(rec, priors)
        mapping.filter_observations(rec, 4.0)
        rec.update_point_3d_errors()
        _adjust(rec, priors)
    (out / "final").mkdir()
    rec.write(out / "final")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("run", type=pathlib.Path, help="output folder of run_benchmark.py")
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = ap.parse_args()
    base = args.run / "ziggurat_sfm" / "database.db"
    if not base.exists():
        sys.exit(f"{base} is missing: run run_benchmark.py with --methods ziggurat_sfm first")
    image_dir, _, gt, gps, truth = load_scene(args.data)
    results_path = args.run / "sensitivity" / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for name in args.variants:
        model, rtk = VARIANTS[name]
        start = time.time()
        rec = solve(base, image_dir, args.run / "sensitivity" / name, model,
                    truth if rtk else gps, rtk)
        row = score(rec, gt, truth, time.time() - start)
        if rec is not None:
            row["params"] = np.round(next(iter(rec.cameras.values())).params, 4).tolist()
        results[name] = row
        results_path.write_text(json.dumps(results, indent=2))
        print("ROW", name, {k: (round(v, 3) if isinstance(v, float) else v)
                            for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
