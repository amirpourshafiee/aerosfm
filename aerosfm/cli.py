"""Command line entry point.

    aerosfm flight.mp4 --srt flight.srt --out result/
    aerosfm photos/ --out result/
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


def build_parser():
    ap = argparse.ArgumentParser(prog="aerosfm", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file or folder of photos")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--srt", help="DJI subtitle file with GPS, for video input")
    ap.add_argument("--csv", help="CSV with columns time,lat,lon,alt (time in video seconds)")
    ap.add_argument("--min-shift", type=float, default=0.08,
                    help="keyframe spacing as a fraction of image width")
    ap.add_argument("--gps-sigma", type=float, nargs=2, default=(2.0, 4.0),
                    metavar=("HORIZ", "VERT"), help="GPS accuracy in meters (RTK: 0.03 0.05)")
    ap.add_argument("--max-image-size", type=int, default=1600)
    ap.add_argument("--learned", action="store_true",
                    help="add ALIKED + LightGlue matches (needs the 'learned' extra)")
    ap.add_argument("--mapper", choices=("incremental", "global"), default="incremental")
    ap.add_argument("--subpixel", action="store_true", help="align keypoint patches")
    ap.add_argument("--undistort", action="store_true",
                    help="export pinhole images and poses (input for 3D Gaussian Splatting)")
    ap.add_argument("--dense", action="store_true", help="dense cloud, DSM and orthophoto")
    ap.add_argument("--dense-size", type=int, default=800)
    ap.add_argument("--depth-prior", action="store_true",
                    help="seed dense stereo with Depth Anything V2")
    return ap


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
    cfg = pipeline.Config(max_image_size=args.max_image_size, gps_sigma=tuple(args.gps_sigma),
                          mapper=args.mapper, subpixel=args.subpixel)
    if args.learned:
        cfg.detectors = ("sift", "aliked")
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
            prior = DepthPrior()
        views, maps = mvs.depth_maps(rec, image_dir, args.dense_size, prior=prior, log=print)
        points, colors, _ = mvs.fuse(views, maps)
        if not len(points):
            print("error: dense stereo produced no consistent points", file=sys.stderr)
            return 1
        meta = products.write_products(args.out / "map", points, colors, origin=origin)
        print(f"[products] {meta['points']} points, {meta['cell_m']:.2f} m cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
