"""Offline camera calibration from photos or a video of a checkerboard (Zhang's method, OpenCV).

The result is written in the format of sfm/camera.json, so it can be passed to ziggurat-sfm with
--camera. A calibration measured on a board does not depend on the scene, which is what a flat
straight down flight cannot give: there the focal length is nearly unobservable.

Two models are supported, named as in COLMAP:
  RADIAL  f, cx, cy, k1, k2          one focal length, no tangential terms
  OPENCV  fx, fy, cx, cy, k1, k2, p1, p2   adds tangential distortion and separate focal lengths
The parameters of both are in the order COLMAP expects. COLMAP puts the origin at the corner of
the first pixel and OpenCV at its centre, so the principal point gets 0.5 pixel added.

Shoot the board at the resolution and zoom you will fly at, at 15 or more distinct angles, with
the corners reaching the edges of the frame. A calibration is only valid for that resolution."""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
MODELS = ("RADIAL", "OPENCV")


def parse_board(text):
    """'9x6' -> (9, 6): the count of inner corners across and down, not of squares."""
    try:
        cols, rows = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"board must look like 9x6, got {text!r}") from None
    if cols < 3 or rows < 3 or cols == rows:
        raise ValueError("the board needs at least 3 by 3 inner corners and cannot be square "
                         "(a square board looks the same turned by 90 degrees)")
    return cols, rows


def board_points(board, square):
    """The corners in the board's own frame, on the z = 0 plane, in the unit of square."""
    cols, rows = board
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return grid


def find_corners(gray, board):
    """Sub-pixel inner corners of the board in a grey image, or None when it is not found."""
    found, corners = cv2.findChessboardCornersSB(gray, board, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        found, corners = cv2.findChessboardCorners(gray, board)
        if not found:
            return None
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
    return corners.reshape(-1, 2).astype(np.float32)


def calibrate(object_points, image_points, size, model="RADIAL"):
    """Solve the intrinsics. object_points and image_points are lists with one array per view,
    size is (width, height). Returns a dict in the camera.json format plus 'rms' (pixels) and
    'views'. Raises ValueError with fewer than 5 usable views."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if len(image_points) < 5:
        raise ValueError(f"need at least 5 views of the board, found {len(image_points)}")
    width, height = size
    guess = float(max(width, height))
    K0 = np.array([[guess, 0, width / 2], [0, guess, height / 2], [0, 0, 1]], np.float64)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3
    if model == "RADIAL":
        flags |= cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
    rms, K, dist, _, _ = cv2.calibrateCamera(object_points, image_points, size, K0, np.zeros(5), flags=flags)
    k1, k2, p1, p2 = (float(v) for v in dist.ravel()[:4])
    cx, cy = float(K[0, 2]) + 0.5, float(K[1, 2]) + 0.5
    if model == "RADIAL":
        params = [float(K[0, 0]), cx, cy, k1, k2]
    else:
        params = [float(K[0, 0]), float(K[1, 1]), cx, cy, k1, k2, p1, p2]
    return {"model": model, "width": int(width), "height": int(height), "params": params,
            "rms": float(rms), "views": len(image_points)}


def hfov_deg(calibration):
    """Horizontal field of view in degrees implied by the calibration."""
    return float(np.degrees(2 * np.arctan(calibration["width"] / 2 / calibration["params"][0])))


def collect(source, board, every=1, limit=60):
    """(object point template inputs) the detected corners of every usable frame of a folder of
    images or of a video. Returns (list of corner arrays, (width, height), frames looked at)."""
    source = pathlib.Path(source)
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        frames = (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files)
    elif source.suffix.lower() in VIDEO_SUFFIXES:
        frames = _video_frames(source, every)
    else:
        raise ValueError(f"{source} is neither a folder of images nor a video")
    found, size, looked = [], None, 0
    for gray in frames:
        if gray is None:
            continue
        looked += 1
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif size != (gray.shape[1], gray.shape[0]):
            raise ValueError("the images are not all the same size")
        corners = find_corners(gray, board)
        if corners is not None:
            found.append(corners)
            if len(found) >= limit:
                break
    return found, size, looked


def _video_frames(path, every):
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        i += 1
    cap.release()


def compare(calibration, solved_path):
    """Percent difference between this calibration's focal length and a solved camera.json,
    or None when they are for different resolutions. Positive means the solved one is longer."""
    solved = json.loads(pathlib.Path(solved_path).read_text())
    if (solved["width"], solved["height"]) != (calibration["width"], calibration["height"]):
        return None
    return 100.0 * (solved["params"][0] / calibration["params"][0] - 1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ziggurat-sfm-calibrate", description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=pathlib.Path, help="folder of board photos, or a video of the board")
    ap.add_argument("--board", default="9x6", help="inner corners across x down (default 9x6)")
    ap.add_argument("--model", choices=MODELS, default="RADIAL",
                    help="RADIAL (default) or OPENCV, which adds tangential terms and a second focal length")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("camera.json"))
    ap.add_argument("--every", type=int, default=10, help="for a video, use every Nth frame (default 10)")
    ap.add_argument("--compare", type=pathlib.Path, metavar="CAMERA_JSON",
                    help="a solved sfm/camera.json: print how far its focal length is from this one")
    args = ap.parse_args(argv)
    try:
        board = parse_board(args.board)
        corners, size, looked = collect(args.source, board, args.every)
        template = board_points(board, 1.0)       # the unit does not matter: only the intrinsics are kept
        result = calibrate([template] * len(corners), corners, size, args.model)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps({k: result[k] for k in ("model", "width", "height", "params")}, indent=2))
    print(f"[calibrate] {result['views']} of {looked} frames had the board; "
          f"{result['model']} reprojection error {result['rms']:.2f} px, "
          f"horizontal field of view {hfov_deg(result):.1f} degrees")
    if result["rms"] > 1.0:
        print("[warning] the error is above 1 px: use sharper photos, a flat board, and more varied angles")
    if args.compare:
        diff = compare(result, args.compare)
        print("[compare] resolutions differ, no comparison" if diff is None else
              f"[compare] the solved focal length is {diff:+.1f}% from the calibrated one")
    print(f"[calibrate] wrote {args.out}; use it with: ziggurat-sfm FLIGHT --camera {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
