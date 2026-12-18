"""Command line entry point.

    Ziggurat SFM flight.mp4 --srt flight.srt --out result/
    Ziggurat SFM photos/ --out result/
"""
import argparse
import pathlib
import sys

import numpy as np

from . import geodesy, keyframes, pipeline, products, telemetry

_IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def load_input(source, out, srt=None, csv=None, min_shift=0.08):
    """Returns (image_dir, names in capture order, {name: (lat, lon, alt)})."""
    source = pathlib.Path(source)
    geo = {}
    if source.is_dir():
        names = sorted(p.name for p in source.iterdir() if p.suffix.lower() in _IMAGES)
        for n in names:
            fix = telemetry.read_exif_gps(source / n)
            if fix:
                geo[n] = fix
        return source, names, geo
    frames = keyframes.select_keyframes(source, out / "frames", min_shift=min_shift)
    names = [f[0] for f in frames]
    track = None
    if srt:
        track = telemetry.parse_dji_srt(pathlib.Path(srt).read_text(errors="replace"))
    elif csv:
        track = telemetry.read_csv_track(csv)
    if track is not None and len(track):
        llh = telemetry.interpolate_track(track, [f[1] for f in frames])
        geo = {n: tuple(p) for n, p in zip(names, llh) if np.isfinite(p).all()}
    return out / "frames", names, geo


def to_enu(geo):
    if not geo:
        return {}, None
    origin = tuple(float(x) for x in next(iter(geo.values())))
    return {n: geodesy.geodetic_to_enu(*p, origin) for n, p in geo.items()}, origin


def focal_from_hfov(image_path, hfov_deg):
    """Focal length in pixels from the horizontal field of view."""
    from PIL import Image

    if not 1 <= hfov_deg <= 170:
        raise ValueError(f"field of view out of range: {hfov_deg}")
    with Image.open(image_path) as im:
        width = im.width
    return width / 2 / np.tan(np.radians(hfov_deg) / 2)


def build_parser():
    ap = argparse.ArgumentParser(prog="ziggurat-sfm", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file or folder of photos")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--srt", help="DJI subtitle file with GPS, for video input")
    ap.add_argument("--csv", help="CSV with columns time,lat,lon,alt (time in video seconds)")
    ap.add_argument("--min-shift", type=float, default=0.08,
                    help="keyframe spacing as a fraction of image width")
    ap.add_argument("--gps-sigma", type=float, nargs=2, default=(2.0, 4.0),
                    metavar=("HORIZ", "VERT"), help="GPS accuracy in meters (RTK: 0.03 0.05)")
    ap.add_argument("--view", choices=("auto", "nadir", "upright"), default="auto",
                    help="how to find which way is up when there is no GPS: nadir (cameras look "
                    "straight down), upright (side-on, street level or oblique, cameras held the "
                    "right way up), or auto (default; a wall seen face-on needs upright)")
    ap.add_argument("--max-image-size", type=int, default=1600)
    ap.add_argument("--ba-ratio", type=float, default=1.5, metavar="R",
                    help="mapping runs a full bundle adjustment each time the model grows by "
                    "this factor (default 1.5; COLMAP uses 1.1, 1.5 saves 22 to 42 percent of "
                    "mapping time with no change in scores on three flights)")
    ap.add_argument("--fast-sift", action="store_true",
                    help="skip SIFT's doubled first image: feature extraction about 3.5 times "
                    "faster, 1.2 to 2.4 times faster overall; reference pose scores change "
                    "by +0.8 to -0.7 AUC@5 (see docs/results.md)")
    ap.add_argument("--hfov", type=float,
                    help="horizontal field of view in degrees, if known (from the drone's "
                         "specification); essential for straight down flights")
    ap.add_argument("--calib-store", type=pathlib.Path, metavar="JSON",
                    help="calibration store: flights that fix focal length well add "
                         "their calibration; flights with the weak focal warning are "
                         "solved again with the stored one held fixed")
    ap.add_argument("--camera-id", metavar="NAME",
                    help="camera name for --calib-store when the photos have no EXIF "
                         "make and model (video frames); one name per physical camera")
    ap.add_argument("--camera", type=pathlib.Path, metavar="CAMERA_JSON",
                    help="calibration to hold fixed: the sfm/camera.json of an earlier "
                         "flight with the same camera and resolution")
    ap.add_argument("--camera-model", choices=("RADIAL", "OPENCV"), default="RADIAL",
                    help="lens model solved from the images. OPENCV adds tangential terms and a "
                         "second focal length, which wide angle and action camera footage may "
                         "need; compare the reprojection error of the two. Ignored with --camera")
    ap.add_argument("--learned", action="store_true",
                    help="add ALIKED + LightGlue matches (needs the 'learned' extra)")
    ap.add_argument("--mapper", choices=("auto", "incremental", "global"), default="auto",
                    help="auto (default): global without GPS, where the incremental mapper can drift "
                    "on a long forward flight, incremental with GPS")
    ap.add_argument("--subpixel", action="store_true", help="align keypoint patches")
    ap.add_argument("--undistort", action="store_true",
                    help="export pinhole images and poses (input for 3D Gaussian Splatting)")
    ap.add_argument("--no-viewer", action="store_true",
                    help="do not write viewer.html (the interactive 3D viewer)")
    ap.add_argument("--dense", action="store_true", help="dense cloud, DSM and orthophoto")
    ap.add_argument("--mask-moving", action="store_true",
                    help="keep moving objects (cars, people) out of the dense cloud, found from "
                    "optical flow that disagrees with the camera poses; it cannot catch "
                    "objects moving along the camera's own direction of travel")
    ap.add_argument("--snap-ground", action="store_true",
                    help="put the dense points that lie near the scene's dominant plane (the "
                    "road or ground) exactly on it; a flat road otherwise comes out as several "
                    "sheets a few centimetres apart (also flattens curbs and low objects "
                    "within 1 percent of the scene's extent of the plane)")
    ap.add_argument("--dense-size", type=int, default=800)
    ap.add_argument("--dense-iterations", type=int, default=None, choices=range(1, 9),
                    metavar="N", help="full size PatchMatch iterations for dense stereo (default "
                    "4, or 2 with --coarse-levels; plain 2 is about half the time of 4 "
                    "with up to 2.4 points less coverage)")
    ap.add_argument("--coarse-levels", type=int, default=0, choices=range(0, 4), metavar="N",
                    help="match on images shrunk by 2, 4, 8 first (N levels, 4 iterations each) and "
                    "start full size matching from that (default 0 = off; 1 is 6 to 16 percent "
                    "faster with the current matcher; ignored with --depth-prior)")
    ap.add_argument("--single-pass", action="store_true",
                    help="skip the cross view check: faster dense stereo, less accurate")
    ap.add_argument("--depth-prior", action="store_true",
                    help="seed dense stereo with Depth Anything V2 (no measured gain)")
    ap.add_argument("--prior-tiles", type=int, default=1,
                    help="with --depth-prior: fit the prior's scale per tile on an N by N grid")
    ap.add_argument("--prior-normals", action="store_true",
                    help="with --depth-prior: also seed surface normals from the prior")
    return ap


def write_viewer_file(out, image_dir):
    """Writes out/viewer.html. A failure here must never fail a finished reconstruction."""
    import json

    try:
        from .viewer import write_viewer

        (out / "inputs.json").write_text(json.dumps({"image_dir": str(pathlib.Path(image_dir).resolve())}))
        dense = out / "map" / "dense.ply"
        write_viewer(out / "viewer.html", out / "sfm" / "sparse", images_dir=image_dir,
                     dense_ply=dense if dense.exists() else None, title=out.resolve().name)
        print(f"[viewer] {out / 'viewer.html'} (open it in a browser, or run: ziggurat-sfm-view {out})")
    except Exception as exc:                              # noqa: BLE001
        print(f"[warn] could not write the 3D viewer: {exc}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    image_dir, names, geo = load_input(args.source, args.out, args.srt, args.csv,
                                       args.min_shift)
    if len(names) < 3:
        print("error: need at least 3 images", file=sys.stderr)
        return 2
    priors, origin = to_enu(geo)
    print(f"[input] {len(names)} frames, {len(priors)} with GPS")
    if not priors:
        print("[warn] no GPS: the model will have arbitrary scale and orientation")
    cfg = pipeline.Config(view=args.view, max_image_size=args.max_image_size, gps_sigma=tuple(args.gps_sigma),
                          mapper=args.mapper, subpixel=args.subpixel,
                          sift_first_octave=0 if args.fast_sift else -1,
                          ba_global_ratio=args.ba_ratio)
    hfov = args.hfov
    if not hfov and pathlib.Path(args.source).is_file():
        from PIL import Image
        from . import lens
        with Image.open(image_dir / names[0]) as im:
            hfov = lens.video_hfov(args.source, im.width, im.height)
        if hfov:
            print(f"[lens] the video says it is a {hfov:.0f} degree lens; pass --hfov to override")
    cfg.camera_model = args.camera_model
    if pathlib.Path(args.source).is_file() and pathlib.Path(args.source).suffix.lower() in (
            ".mp4", ".mov", ".m4v", ".avi", ".mkv"):
        print("[warn] video frames come from a rolling shutter sensor, which COLMAP does not model: "
              "expect residual error on fast flights, and keep the speed low or the shutter fast")
    if hfov:
        cfg.focal_px = focal_from_hfov(image_dir / names[0], hfov)
    if args.camera:
        if args.mapper == "global":
            print("error: --camera needs the incremental mapper", file=sys.stderr)
            return 2
        try:
            cfg.camera_model, cfg.camera_params = pipeline.load_camera(args.camera,
                                                                       image_dir / names[0])
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: cannot use {args.camera}: {exc}", file=sys.stderr)
            return 2
    if args.learned:
        cfg.detectors = ("sift", "aliked")
    if args.calib_store:
        from . import calib_store

        key = calib_store.camera_key(image_dir / names[0], args.camera_id)
        rec, report = pipeline.reconstruct_with_store(
            image_dir, names, args.out / "sfm", args.calib_store, key, priors, cfg,
            cache=args.out / "cache", source=args.source)
    else:
        rec, report = pipeline.reconstruct(image_dir, names, args.out / "sfm", priors, cfg,
                                           cache=args.out / "cache")
    if args.undistort:
        import pycolmap

        pycolmap.undistort_images(args.out / "undistorted", args.out / "sfm" / "sparse",
                                  image_dir)
        print(f"[export] pinhole images and model in {args.out / 'undistorted'}")
    if args.dense:
        from .dense import mvs

        prior = None
        if args.depth_prior:
            from .dense.prior import DepthPrior
            prior = DepthPrior(tiles=args.prior_tiles, normals=args.prior_normals)
        coarse = args.coarse_levels if prior is None else 0
        iterations = args.dense_iterations or (2 if coarse else 4)
        views, maps = mvs.depth_maps(rec, image_dir, args.dense_size, prior=prior, log=print,
                                     geometric=not args.single_pass, iterations=iterations,
                                     coarse_levels=coarse,
                                     geometric_iterations=iterations if coarse else None)
        exclude = None
        if args.mask_moving:
            from . import dynamic
            exclude = dynamic.moving_masks(views, log=print)
        origins = [] if args.snap_ground else None
        points, colors, _ = mvs.fuse(views, maps, exclude=exclude, origins=origins)
        if not len(points):
            print("error: dense stereo produced no consistent points", file=sys.stderr)
            return 1
        if args.snap_ground:
            from . import ground
            tol = ground.default_tolerance(points)
            n, a0, frac = ground.fit_plane(points, tolerance=tol)
            ok, why = ground.snap_verdict(frac) if n is not None else (False, "no plane found")
            if not ok:
                print(f"[ground] points left as they are: {why}")
            else:
                points, moved = ground.snap_along_rays(points, np.concatenate(origins), n, a0, tol)
                print(f"[ground] {moved} of {len(points)} points snapped to the dominant plane")
        meta = products.write_products(args.out / "map", points, colors, origin=origin)
        print(f"[products] {meta['points']} points, {meta['cell_m']:.2f} m cells")
    if not args.no_viewer:
        write_viewer_file(args.out, image_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
