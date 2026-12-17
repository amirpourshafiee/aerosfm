"""ziggurat-sfm-view: open a reconstruction in an interactive 3D viewer.

    ziggurat-sfm-view result/                       # a folder written by Ziggurat SFM
    ziggurat-sfm-view result/ --images photos/      # also embed the photos
    ziggurat-sfm-view model/sparse --dense dense.ply
"""
import argparse
import json
import pathlib
import sys
import webbrowser

from .export import write_viewer


def find_inputs(path):
    """Returns (sparse_dir, dense_ply or None, images_dir or None) for a result folder
    written by Ziggurat SFM, or for a COLMAP sparse folder."""
    path = pathlib.Path(path)
    if (path / "points3D.bin").exists() or (path / "points3D.txt").exists():
        return path, None, None
    sparse = path / "sfm" / "sparse"
    if not sparse.exists():
        sparse = path / "sparse"
    if not sparse.exists():
        raise FileNotFoundError(f"no COLMAP model found in {path} (looked for sfm/sparse and sparse)")
    dense = next((p for p in (path / "map" / "dense.ply", path / "dense.ply") if p.exists()), None)
    images = None
    info = path / "inputs.json"
    if info.exists():
        try:
            images = pathlib.Path(json.loads(info.read_text())["image_dir"])
        except (OSError, KeyError, ValueError):
            images = None
    return sparse, dense, images


def build_parser():
    ap = argparse.ArgumentParser(prog="ziggurat-sfm-view", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", type=pathlib.Path,
                    help="folder written by Ziggurat SFM, or a COLMAP sparse model folder")
    ap.add_argument("--images", type=pathlib.Path, help="photo folder, to show the images and their SIFT keypoints")
    ap.add_argument("--dense", type=pathlib.Path, help="dense point cloud (binary PLY)")
    ap.add_argument("-o", "--out", type=pathlib.Path, help="output HTML (default: viewer.html next to the result)")
    ap.add_argument("--max-dense", type=int, default=800_000, metavar="N",
                    help="show at most N dense points (default 800000; the file grows with N)")
    ap.add_argument("--thumb", type=int, default=480, metavar="PX", help="embedded photo size (default 480)")
    ap.add_argument("--max-unmatched", type=int, default=2500, metavar="N",
                    help="unmatched SIFT keypoints kept per image (default 2500)")
    ap.add_argument("--no-surface", action="store_true", help="do not build the surface mesh from the dense cloud")
    ap.add_argument("--no-shapes", action="store_true",
                    help="keep raw heights: do not snap tall non-green objects to rectangles, circles and flat tops")
    ap.add_argument("--no-ortho", action="store_true", help="do not build the orthophoto texture (needs photos)")
    ap.add_argument("--ortho-size", type=int, default=3072, metavar="PX",
                    help="orthophoto texture size on the long side (default 3072, at most 4096 is safe)")
    ap.add_argument("--surface-cells", type=int, default=400_000, metavar="N",
                    help="at most N height grid cells for the surface (default 400000; mesh detail and file size)")
    ap.add_argument("--title")
    ap.add_argument("--no-open", action="store_true", help="write the file but do not open the browser")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        sparse, dense, images = find_inputs(args.result)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dense = args.dense or dense
    images = args.images or images
    if images is not None and not images.is_dir():
        print(f"[warn] photo folder {images} not found: the viewer will show no photos")
        images = None
    if images is None:
        print("[note] no --images given: the viewer will show keypoints on a blank frame")
    out = args.out or (args.result if args.result.is_dir() and sparse != args.result else sparse.parent) / "viewer.html"
    try:
        write_viewer(out, sparse, images_dir=images, dense_ply=dense, max_dense=args.max_dense,
                     thumb_size=args.thumb, max_unmatched=args.max_unmatched, title=args.title,
                     surface=not args.no_surface, surface_cells=args.surface_cells, shapes=not args.no_shapes,
                     ortho=not args.no_ortho, ortho_size=args.ortho_size)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"[viewer] {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
