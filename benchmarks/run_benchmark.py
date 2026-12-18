"""Compare Ziggurat SFM with stock COLMAP on a UAVScenes subset.

GPS given to every method that uses it is the flight's RTK (Real Time
Kinematic) log degraded to consumer drone quality (correlated bias plus white
noise). Raw RTK is not used as input, because the reference poses were derived
with it and that would be circular.
"""
import argparse
import json
import pathlib
import re
import shutil
import sys
import time

import numpy as np
import pycolmap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ziggurat_sfm import features, geodesy, mapping, metrics, pipeline, telemetry  # noqa: E402


def load_scene(data_dir, gps_seed=0):
    data = pathlib.Path(data_dir)
    ref = json.loads((data / "reference.json").read_text())
    names = [pathlib.PurePosixPath(e["OriginalImageName"]).name for e in ref]
    stamps = np.array([float(n[:-4]) for n in names])
    gt = {}
    for name, e in zip(names, ref):
        T = np.array(e["T4x4"])                      # camera to world
        gt[name] = (T[:3, :3].T, T[:3, 3])

    track = telemetry.read_csv_track(data / "rtk.csv", time_col="headerstamp")
    llh = telemetry.interpolate_track(track, stamps)
    origin = tuple(llh[np.isfinite(llh[:, 0])][0])
    rtk = geodesy.geodetic_to_enu(llh[:, 0], llh[:, 1], llh[:, 2], origin)

    # Consumer grade GPS: slowly varying bias (60 s memory) plus white noise.
    rng = np.random.default_rng(gps_seed)
    sig = np.array([1.0, 1.0, 2.0])
    bias, last, gps = rng.normal(0, sig), stamps[0], {}
    for name, t, p in zip(names, stamps, rtk):
        a = np.exp(-(t - last) / 60.0)
        bias, last = a * bias + np.sqrt(1 - a * a) * rng.normal(0, sig), t
        if np.isfinite(p).all():
            gps[name] = p + bias + rng.normal(0, sig)
    truth_enu = {n: p for n, p in zip(names, rtk) if np.isfinite(p).all()}
    return data / "images", names, gt, gps, truth_enu


def score(rec, gt, truth_enu, seconds, align_to=None):
    """align_to: GPS positions, for models that have not been georeferenced."""
    if rec is None:
        return {"failed": True, "seconds": seconds}
    if align_to:
        mapping.georeference(rec, align_to)
    est = mapping.camera_poses(rec)
    out = metrics.evaluate_poses(est, gt)
    err = [np.linalg.norm(est[n][1] - truth_enu[n]) for n in est if n in truth_enu]
    cam = next(iter(rec.cameras.values()))
    out.update(georef_median_m=float(np.median(err)), seconds=seconds,
               points=rec.num_points3D(),
               reprojection_px=rec.compute_mean_reprojection_error(),
               focal_px=float(cam.params[0]))
    return out


def colmap_database(out, image_dir, names, max_image_size):
    db = out / f"colmap_{max_image_size}.db"
    meta = db.with_suffix(".json")
    if not meta.exists():
        start = time.time()
        features.extract_sift(db, image_dir, names, max_image_size=max_image_size)
        pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
        meta.write_text(json.dumps({"seconds": time.time() - start}))
    return db, json.loads(meta.read_text())["seconds"]


def tuned_database(db):
    """Same features and matches, but the richer camera model, so that COLMAP
    gets the same lens model and optical centre freedom as this pipeline."""
    tuned = db.with_name(db.stem + "_radial.db")
    shutil.copy(db, tuned)
    with pycolmap.Database.open(tuned) as handle:
        for cam in handle.read_all_cameras():
            f, cx, cy, _ = cam.params
            cam.model = pycolmap.CameraModelId.RADIAL
            cam.params = [f, cx, cy, 0.0, 0.0]
            handle.update_camera(cam)
    return tuned


def run_baseline(method, out, image_dir, names, gt, gps, truth_enu):
    """colmap*: stock COLMAP. *_tuned: RADIAL camera and optical centre refined."""
    size = 3200 if "fullres" in method else 1600
    db, front = colmap_database(out, image_dir, names, size)
    start = time.time()
    tuned = method.endswith("_tuned")
    use_gps = "_gps" in method
    if tuned:
        db = tuned_database(db)
    if use_gps:
        gdb = out / f"{method}.db"
        shutil.copy(db, gdb)
        mapping.write_pose_priors(gdb, gps, (2.0, 4.0))
        db = gdb
    if method == "colmap_global":
        rec = mapping.run_global(db, image_dir, out / method)
    elif method in ("colmap", "colmap_fullres", "colmap_tuned", "colmap_gps",
                    "colmap_gps_tuned", "colmap_fullres_tuned"):
        rec = mapping.run_incremental(db, image_dir, out / method, use_priors=use_gps,
                                      refine_principal_point=tuned)
    else:
        raise ValueError(method)
    seconds = front + time.time() - start
    return score(rec, gt, truth_enu, seconds, align_to=gps)


# No GPS, automatic mapper, with one change each (tried against the ATE gap on AMvalley01)
NOGPS_VARIANTS = {
    "ziggurat_sfm_nogps_retri": {"retriangulate": True},
    "ziggurat_sfm_nogps_rounds4": {"refine_rounds": 4},
    "ziggurat_sfm_nogps_fixedcentre": {"self_calibrate": False},
}

ABLATIONS = {
    "ziggurat_sfm": {},
    "learned_features": {"detectors": ("sift", "aliked")},
    "aliked_only": {"detectors": ("aliked",)},
    "orb_only": {"detectors": ("orb",)},
    "akaze_only": {"detectors": ("akaze",)},
    "kaze_only": {"detectors": ("kaze",)},
    "superpoint_only": {"detectors": ("superpoint",)},
    "superpoint_plus_sift": {"detectors": ("sift", "superpoint")},
    "global_mapper": {"mapper": "global"},
    "global_retriangulate": {"mapper": "global", "retriangulate": True},
    "subpixel": {"subpixel": True},
    "no_gps_ba": {"gps_bundle_adjustment": False},
    "no_self_calibration": {"self_calibrate": False},
    "simple_radial": {"camera_model": "SIMPLE_RADIAL"},
    "sift_octave0": {"sift_first_octave": 0},
    "size_1200": {"max_image_size": 1200},
    "size_1200_octave0": {"max_image_size": 1200, "sift_first_octave": 0},
    "features_4096": {"max_features": 4096},
    "ba_ratio_1_5": {"ba_global_ratio": 1.5},
    "ba_ratio_2_0": {"ba_global_ratio": 2.0},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--gps-seed", type=int, default=0,
                    help="random draw of the simulated consumer GPS error (0 is the "
                         "draw used in every published table)")
    ap.add_argument("--methods", nargs="+",
                    default=["ziggurat_sfm", "colmap", "colmap_global", "colmap_gps",
                             "colmap_tuned", "colmap_gps_tuned"])
    args = ap.parse_args()
    image_dir, names, gt, gps, truth_enu = load_scene(args.data, args.gps_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for method in args.methods:
        k = re.fullmatch(r"ziggurat_sfm_nogps_k(\d+)", method)
        if method in NOGPS_VARIANTS or k or method in ("ziggurat_sfm_nogps", "ziggurat_sfm_nogps_incremental", "ziggurat_sfm_nogps_exhaustive"):
            # The default mode of the command line tool: no GPS, automatic mapper (global).
            # Scale and georeference are unknown, so only the scale free and aligned numbers
            # (AUC, rotation, ATE after a best fit) mean anything; georef_median_m does not.
            start = time.time()
            rec, report = pipeline.reconstruct(
                image_dir, names, args.out / method, priors={},
                cfg=pipeline.Config(**NOGPS_VARIANTS.get(method, {}), mapper="incremental" if method.endswith("incremental") else "auto",
                                    exhaustive_below=1000 if method.endswith("exhaustive") else 25,
                                    **({"retrieval_neighbors": int(k.group(1))} if k else {})),
                cache=args.out / "cache")
            row = score(rec, gt, truth_enu, time.time() - start)
            row.update(mapper=report["mapper"], pairs=report["pairs"], timings=report["timings"],
                       warnings=report["warnings"])
        elif method in ABLATIONS:
            cfg = pipeline.Config(**ABLATIONS[method])
            start = time.time()
            rec, report = pipeline.reconstruct(
                image_dir, names, args.out / method, priors=gps, cfg=cfg,
                cache=args.out / "cache")
            seconds = time.time() - start
            row = score(rec, gt, truth_enu, seconds)     # already georeferenced
            row.update(mapper=report["mapper"], pairs=report["pairs"], timings=report["timings"])
        else:
            row = run_baseline(method, args.out, image_dir, names, gt, gps, truth_enu)
        results[method] = row
        results_path.write_text(json.dumps(results, indent=2))
        print(method, {k: (round(v, 3) if isinstance(v, float) else v)
                       for k, v in row.items() if k != "timings"}, flush=True)


if __name__ == "__main__":
    main()
