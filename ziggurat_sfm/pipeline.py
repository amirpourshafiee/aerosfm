"""End to end sparse reconstruction.

The defaults are the variants that measured best on the development scene;
the alternatives stay available so that the comparison can be repeated."""
import copy
import dataclasses
import json
import pathlib
import shutil
import time

import numpy as np

from . import features, focal_check, mapping, pairs as pairing, subpixel


@dataclasses.dataclass
class Config:
    detectors: tuple = ("sift",)         # add "aliked" for ALIKED + LightGlue
    camera_model: str = "RADIAL"         # f, cx, cy, k1, k2
    max_image_size: int = 1600
    sift_first_octave: int = -1          # 0 skips the doubled image: about 3 times faster extraction
    max_features: int = 8192             # per image, SIFT
    ba_global_ratio: float = 1.5         # incremental mapper: full adjustment each time the model grows this much (COLMAP: 1.1)
    sequential_window: int = 4
    spatial_neighbors: int = 8
    retrieval_neighbors: int = 32        # pairs per image without GPS; 10 gave AUC@5 85.4, 32 gave 93.3 on AMtown01
    mapper: str = "incremental"          # or "global", or "auto" (global without GPS, else incremental)
    self_calibrate: bool = True          # also solve for the optical centre
    min_heading_spread: float = 0.3      # below this it is not observable
    view: str = "auto"                   # camera geometry without GPS: auto, nadir or upright
    focal_px: float = None               # known focal length, if any
    camera_params: tuple = None          # full calibration for camera_model, held fixed
    min_tilt_spread: float = 1.5         # degrees; below, focal is not observable
    weak_focal_pct: float = focal_check.WEAK_FOCAL_PCT  # warn above this focal uncertainty
    gps_bundle_adjustment: bool = True
    refine_rounds: int = 2               # 0 skips the final adjustment
    retriangulate: bool = False          # rebuild all points before each round
    subpixel: bool = False               # align keypoint patches, then adjust
    gps_sigma: tuple = (2.0, 4.0)        # horizontal, vertical meters
    exhaustive_below: int = 25
    seed: int = 0


def save_camera(path, rec):
    """Write the solved camera so a later flight can reuse it (--camera)."""
    cam = next(iter(rec.cameras.values()))
    pathlib.Path(path).write_text(json.dumps(
        {"model": cam.model.name, "width": cam.width, "height": cam.height,
         "params": [float(v) for v in cam.params]}, indent=2))


def load_camera(path, image_path):
    """(model, params) from save_camera, checked against the image it will be
    used on: a calibration is only valid at the resolution it was solved at."""
    from PIL import Image

    data = json.loads(pathlib.Path(path).read_text())
    with Image.open(image_path) as im:
        size = im.size
    if size != (data["width"], data["height"]):
        raise ValueError(f"camera file is for {data['width']}x{data['height']} images, "
                         f"these are {size[0]}x{size[1]}")
    return data["model"], tuple(data["params"])


def choose_pairs(names, priors, cfg, image_dir=None):
    n = len(names)
    if n <= cfg.exhaustive_below:
        return {(i, j) for i in range(n) for j in range(i + 1, n)}
    chosen = pairing.sequential_pairs(n, cfg.sequential_window)
    pos = np.array([priors.get(name, [np.nan] * 3) for name in names], float)
    if np.isfinite(pos[:, 0]).sum() >= 0.8 * n:
        chosen |= pairing.spatial_pairs(pos, cfg.spatial_neighbors, cfg.sequential_window)
    else:
        desc = [features.thumbnail_descriptors(pathlib.Path(image_dir) / m) for m in names]
        chosen |= pairing.retrieval_pairs(pairing.vlad_descriptors(desc), cfg.retrieval_neighbors)
    return chosen


MIN_HFOV, MAX_HFOV, ASSUMED_HFOV = 25.0, 120.0, 75.0     # degrees of horizontal field of view


def _hfov(rec):
    """Horizontal field of view in degrees of the first camera of a reconstruction."""
    cam = next(iter(rec.cameras.values()))
    return float(np.degrees(2 * np.arctan(cam.width / 2 / cam.params[0])))


def _focal_to_hold(given, solved, width):
    """Focal length (pixels) to pin and map again, or None when the solved one can stay. With a
    given focal length, the solved one has drifted when it is more than 30 percent off. Without
    one, it has when the lens is wider or narrower than any drone's (MIN_HFOV to MAX_HFOV)."""
    if given:
        return float(given) if abs(np.log(solved / given)) > 0.3 else None
    hfov = np.degrees(2 * np.arctan(width / 2 / solved))
    if MIN_HFOV <= hfov <= MAX_HFOV:
        return None
    return float(width / 2 / np.tan(np.radians(ASSUMED_HFOV) / 2))


def _map(db, image_dir, work, cfg, log, refine_focal=True):
    """Initial model. Returns (rec, whether the optical centre is being solved).

    A centred optical axis is only a guess, and a wrong one bends the model. It
    can be solved for when the images are turned different ways (opposing flight
    lines, orbits); otherwise it trades off against camera tilt."""
    if cfg.camera_params is not None:          # calibrated: solve poses and points only
        return mapping.run_incremental(db, image_dir, work / "incremental", seed=cfg.seed,
                                       refine_focal_length=False, refine_extra_params=False,
                                       global_ba_ratio=cfg.ba_global_ratio), False
    if cfg.mapper == "global":
        rec = mapping.run_global(db, image_dir, work / "global", cfg.seed, refine_focal)
        if rec is None:
            return None, False
        spread = mapping.heading_spread(rec)
        return rec, bool(cfg.self_calibrate and spread > cfg.min_heading_spread)
    if cfg.mapper != "incremental":
        raise ValueError(f"unknown mapper: {cfg.mapper}")
    name = "incremental" if refine_focal else "incremental_focal"
    rec = mapping.run_incremental(db, image_dir, work / name, seed=cfg.seed,
                                  refine_principal_point=cfg.self_calibrate,
                                  refine_focal_length=refine_focal,
                                  global_ba_ratio=cfg.ba_global_ratio)
    if rec is None or not cfg.self_calibrate:
        return rec, False
    spread = mapping.heading_spread(rec)
    if spread > cfg.min_heading_spread and mapping.plausible_intrinsics(rec):
        return rec, True
    log(f"[mapping] optical centre not observable (heading spread {spread:.2f}), "
        "mapping again with it fixed")
    return mapping.run_incremental(db, image_dir, work / f"{name}_fixed", seed=cfg.seed,
                                   refine_focal_length=refine_focal,
                                   global_ba_ratio=cfg.ba_global_ratio), False


def _refine(rec, db, image_dir, work, anchor, free_centre, refine_focal, cfg, log):
    """Final adjustment, anchored to GPS when anchor is given."""
    before = copy.deepcopy(rec)
    kwargs = dict(priors=anchor, rounds=cfg.refine_rounds, retriangulate=cfg.retriangulate,
                  seed=cfg.seed, refine_focal_length=refine_focal,
                  refine_extra_params=cfg.camera_params is None)
    out, history = mapping.refine(rec, db, image_dir, work / "refine",
                                  refine_principal_point=free_centre, **kwargs)
    if free_centre and not mapping.plausible_intrinsics(out):
        log("[refine] self calibration ran away, keeping the optical centre fixed")
        free_centre = False
        out, history = mapping.refine(before, db, image_dir, work / "refine_fixed", **kwargs)
    return out, history, free_centre


def _check_focal(rec, report, refine_focal, free_centre, cfg, gps_sigma, log):
    """Record how firmly the flight fixes the solved focal length, and warn if
    it does not. Skipped when the focal length was held."""
    report["focal_uncertainty_pct"] = None
    report["focal_pct_per_centre_px"] = None
    if not refine_focal:
        return
    sigma, pull = focal_check.summary(rec, gps_sigma, refine_principal_point=free_centre,
                                      refine_extra_params=cfg.camera_params is None)
    report["focal_uncertainty_pct"] = sigma
    report["focal_pct_per_centre_px"] = pull
    log("[camera] focal length uncertainty from geometry alone: "
        + ("not computed" if sigma is None else f"{sigma:.3f}%"))
    already = any("focal length" in w for w in report["warnings"])
    if sigma is not None and sigma > cfg.weak_focal_pct and not already:
        centre = ""
        if pull is not None:
            centre = (f" The focal length here follows the optical centre ({max(map(abs, pull)):.2f}% "
                      "per pixel), which is the usual way it goes wrong.")
        report["warnings"].append(
            f"this flight fixes the focal length only weakly (+-{sigma:.2f}% from noise "
            "alone; small model errors can add several times that), so heights and "
            "distances may be off by a few percent." + centre + " Reuse a calibration from "
            "another flight (--camera), use RTK GPS (--gps-sigma), or tilt the camera in part "
            "of the flight. Flying at two heights helps only with RTK GPS.")
        log("[warning] " + report["warnings"][-1])


def _first_attempt(cfg, mapper):
    """The configuration for the first mapper the automatic choice tries. The global mapper also
    rebuilds its points from the final poses (retriangulation): without it, AMvalley01 ended with
    0.44 m ATE, and with it 0.18 m, the same as the incremental mapper, while the other two
    scenes moved by under 0.4 AUC@5 points and 0.03 m."""
    return dataclasses.replace(cfg, mapper=mapper,
                               retriangulate=cfg.retriangulate or mapper == "global")


def reconstruct(image_dir, names, work_dir, priors=None, cfg=None, cache=None, log=print):
    """Returns (pycolmap.Reconstruction, report dict). names are in capture
    order; priors maps name to an ENU position in meters."""
    cfg = cfg or Config()
    if cfg.mapper == "auto":
        # Without GPS the incremental mapper can drift badly on a long forward flight (on a
        # straight video the camera pitch crept 54 degrees and the path stopped advancing); the
        # global mapper's rotation averaging held it at 0 degrees of creep. GPS anchors the
        # incremental mapper, and a calibrated camera needs it.
        first = "global" if not priors and cfg.camera_params is None else "incremental"
        try:
            return reconstruct(image_dir, names, work_dir, priors,
                               _first_attempt(cfg, first), cache, log)
        except RuntimeError as err:
            if first != "global":
                raise
            log(f"[mapping] the global mapper failed ({err}); trying the incremental mapper")
            return reconstruct(image_dir, names, work_dir, priors,
                               dataclasses.replace(cfg, mapper="incremental"), cache, log)
    if cfg.camera_params is not None and cfg.mapper != "incremental":
        raise ValueError("camera_params is only supported by the incremental mapper")
    priors = dict(priors or {})
    work = pathlib.Path(work_dir)
    if work.exists():
        for stale in ("global", "incremental", "incremental_fixed", "incremental_focal",
                      "incremental_focal_fixed", "refine", "refine_fixed",
                      "sparse", "database.db"):
            p = work / stale
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    work.mkdir(parents=True, exist_ok=True)
    report = {"config": dataclasses.asdict(cfg), "images": len(names), "timings": {}}
    total = time.time()

    chosen = choose_pairs(names, priors, cfg, image_dir)
    report["pairs"] = len(chosen)
    log(f"[pairs] {len(chosen)} of {len(names) * (len(names) - 1) // 2}")
    db = features.build_database(work, image_dir, names, chosen, cfg.detectors,
                                 cfg.camera_model, cfg.max_image_size, cache,
                                 report["timings"], cfg.max_features, cfg.sift_first_octave)
    if priors:
        mapping.write_pose_priors(db, priors, cfg.gps_sigma)
    if cfg.camera_params is not None:
        mapping.set_camera_params(db, cfg.camera_params)
    elif cfg.focal_px:
        mapping.set_focal_length(db, cfg.focal_px)

    start = time.time()
    rec, free_centre = _map(db, image_dir, work, cfg, log)
    if rec is None:
        raise RuntimeError("reconstruction failed: no model could be built")
    refine_focal = cfg.camera_params is None
    report["warnings"] = []
    report["tilt_spread_deg"] = mapping.tilt_spread(rec)
    if refine_focal and report["tilt_spread_deg"] < cfg.min_tilt_spread:
        if cfg.focal_px:
            log("[mapping] camera always points the same way: holding the given focal length")
            refine_focal = False
            rec, free_centre = _map(db, image_dir, work, cfg, log, refine_focal)
        else:
            report["warnings"].append(
                "focal length cannot be recovered from a flight whose camera always points "
                "the same way; heights may be scaled wrongly. Pass the focal length "
                "(--hfov) or tilt the camera in part of the flight.")
            log("[warning] " + report["warnings"][-1])
    hfov = _hfov(rec)
    cam0 = next(iter(rec.cameras.values()))
    given = cfg.focal_px
    if refine_focal and (hold := _focal_to_hold(given, cam0.params[0], cam0.width)):
        # A video has no lens metadata and the focal length of a nearly constant view cannot be
        # observed, so the solver can wander to a lens no drone has (170 degrees on a nadir clip,
        # which flattened a city block to a tenth of a percent of its width). Hold the given
        # focal length, or a typical drone lens, instead.
        held = hold
        cfg = dataclasses.replace(cfg, focal_px=held)
        mapping.set_focal_length(db, held)
        refine_focal = False
        rec, free_centre = _map(db, image_dir, work, cfg, log, refine_focal)
        if rec is None:
            raise RuntimeError("reconstruction failed: no model could be built")
        report["warnings"].append(
            f"the solved lens was {hfov:.0f} degrees wide, "
            + ("far from the one given" if given else "which no drone has")
            + f"; held {_hfov(rec):.0f} degrees instead"
            + ("" if given else " (assumed)") + ", so heights and distances are only as good as "
            "that lens. Pass the real field of view with --hfov.")
        report["held_hfov_deg"] = _hfov(rec)
        log("[warning] " + report["warnings"][-1])
    report["mapper"] = cfg.mapper
    report["timings"]["mapping"] = time.time() - start

    start = time.time()
    georeferenced = bool(priors) and mapping.georeference(rec, priors)
    report["georeferenced"] = georeferenced
    if georeferenced:
        report["turned_up_deg"], report["view_mode"] = 0.0, "georeferenced"
    else:
        report["turned_up_deg"], report["view_mode"] = mapping.orient_up(rec, cfg.view)
        for note in (mapping.view_note(cfg.view, report["view_mode"]),
                     mapping.height_note(report["view_mode"], refine_focal)):
            if note:
                report["warnings"].append(note)
                log("[warning] " + note)
    anchor = priors if georeferenced and cfg.gps_bundle_adjustment else None
    if cfg.refine_rounds:
        rec, report["refinement"], free_centre = _refine(
            rec, db, image_dir, work, anchor, free_centre, refine_focal, cfg, log)
    if cfg.subpixel:
        moved, tried = subpixel.refine_tracks(rec, image_dir)
        report["subpixel"] = {"moved": moved, "tried": tried}
        rec, _ = mapping.refine(rec, db, image_dir, work / "refine", priors=anchor, rounds=1,
                                retriangulate=False, refine_principal_point=free_centre,
                                refine_focal_length=refine_focal,
                                refine_extra_params=cfg.camera_params is None)
    if georeferenced and anchor is None:
        mapping.georeference(rec, priors)
    report["principal_point_refined"] = free_centre
    _check_focal(rec, report, refine_focal, free_centre, cfg,
                 cfg.gps_sigma if anchor else None, log)
    report["timings"]["refinement"] = time.time() - start
    report["timings"]["total"] = time.time() - total
    report["registered"] = rec.num_reg_images()
    report["points"] = rec.num_points3D()
    report["reprojection_px"] = rec.compute_mean_reprojection_error()
    report["mean_track_length"] = rec.compute_mean_track_length()
    (work / "sparse").mkdir(exist_ok=True)
    rec.write(work / "sparse")
    save_camera(work / "camera.json", rec)
    (work / "report.json").write_text(json.dumps(report, indent=2, default=str))
    log(f"[done] {report['registered']}/{len(names)} images, {report['points']} points, "
        f"{report['reprojection_px']:.2f} px, optical centre "
        f"{'solved' if free_centre else 'fixed'}")
    return rec, report


def reconstruct_with_store(image_dir, names, work_dir, store, key, priors=None, cfg=None,
                           cache=None, source=None, log=print):
    """reconstruct, then use a calibration store (calib_store):

    - focal length well fixed: offer the calibration to the store;
    - weak focal length and a stored calibration for this camera: solve again
      in work_dir/calibrated with it held fixed and return that model. The self
      calibrated report is kept under report["self_calibrated"].
    """
    from . import calib_store

    cfg = cfg or Config()
    work_dir = pathlib.Path(work_dir)
    rec, report = reconstruct(image_dir, names, work_dir, priors, cfg, cache, log)
    sigma = report.get("focal_uncertainty_pct")
    if key is None:
        log("[calibration] camera not identified (no EXIF make or model; pass a camera id): "
            "store not used")
        return rec, report
    if cfg.camera_params is not None:
        return rec, report
    weak = any("focal length" in w for w in report["warnings"])
    if not weak:
        if calib_store.remember(store, key, calib_store.camera_of(rec), sigma,
                                cfg.weak_focal_pct, source or work_dir):
            log(f"[calibration] stored for {key} (focal uncertainty {sigma:.3f} percent)")
        return rec, report
    stored = calib_store.lookup(store, key)
    if stored is None:
        log(f"[calibration] weak focal length and nothing stored for {key}")
        return rec, report
    if cfg.mapper != "incremental":
        log("[calibration] a stored calibration needs the incremental mapper: not reused")
        return rec, report
    log(f"[calibration] weak focal length: solving again with the calibration from "
        f"{stored['source']}")
    fixed = dataclasses.replace(cfg, camera_model=stored["model"],
                                camera_params=tuple(stored["params"]))
    rec2, report2 = reconstruct(image_dir, names, work_dir / "calibrated", priors, fixed,
                                cache, log)
    self_focal = float(next(iter(rec.cameras.values())).params[0])
    report2["self_calibrated"] = {k: report[k] for k in
                                  ("focal_uncertainty_pct", "reprojection_px", "registered",
                                   "warnings") if k in report}
    report2["self_calibrated"]["focal_px"] = self_focal
    report2["calibration_reused"] = {"source": stored["source"], "key": key,
                                     "focal_px": float(stored["params"][0]),
                                     "stored_focal_uncertainty_pct": stored["focal_sigma_pct"]}
    (work_dir / "calibrated" / "report.json").write_text(json.dumps(report2, indent=2, default=str))
    return rec2, report2
