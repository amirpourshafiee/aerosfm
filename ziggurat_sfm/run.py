"""One command from a folder of photos to an open 3D viewer.

    ziggurat-sfm-run photos/                 full run: poses, dense surface, orthophoto, viewer
    ziggurat-sfm-run photos/ --quick         sparse model only, a few minutes
    ziggurat-sfm-run photos/ --out result/   choose where the results go

Anything this command does not know is passed on to `ziggurat-sfm` (for example --hfov 84 or
--gps-sigma 0.03 0.05), so every option of the full pipeline is still available."""
import argparse
import pathlib
import sys
import webbrowser

_IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_VIDEOS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def build_parser():
    ap = argparse.ArgumentParser(prog="ziggurat-sfm-run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=pathlib.Path, help="folder of photos (or a video file)")
    ap.add_argument("--out", type=pathlib.Path,
                    help="result folder (default: <source>_ziggurat_sfm next to the source)")
    ap.add_argument("--quick", action="store_true",
                    help="sparse model only (no dense surface or orthophoto) with faster SIFT")
    ap.add_argument("--no-open", action="store_true", help="do not open the viewer when done")
    return ap


def check_source(source):
    """Returns an error message, or None when the source can be reconstructed."""
    if not source.exists():
        return f"{source} does not exist"
    if source.is_dir():
        n = sum(1 for p in source.iterdir() if p.suffix.lower() in _IMAGES)
        if n < 3:
            return f"{source} holds {n} photos (jpg, png, tif); at least 3 are needed"
    elif source.suffix.lower() not in _VIDEOS:
        return f"{source} is neither a folder of photos nor a video file"
    return None


def main(argv=None):
    from . import cli

    args, rest = build_parser().parse_known_args(argv)
    problem = check_source(args.source)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    source = args.source.resolve()
    out = args.out or source.with_name(source.stem + "_ziggurat_sfm")
    flags = ["--fast-sift"] if args.quick else ["--dense"]
    print(f"[run] {source} -> {out}  ({'quick, sparse only' if args.quick else 'full: dense surface and orthophoto'})")
    code = cli.main([str(source), "--out", str(out), *flags, *rest])
    if code:
        return code
    page = out / "viewer.html"
    if not page.exists():
        print(f"[warn] the viewer page was not written; results are in {out}")
        return 1
    print(f"[run] done: {page}")
    if not args.no_open:
        webbrowser.open(page.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
