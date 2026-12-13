"""Line the laser scans up with the photos before judging depth against them.

    python benchmarks/align_laser.py data/AMtown01

Two things are needed to put a LiDAR (Light Detection And Ranging) point on the
right pixel. The camera matrix must be the one the scanner calibration was made
with (see lidar_pose_check.py), not the matrix of the dataset's 3D map. And in
these recordings the scans still sit half a metre to 1.3 m to one side of the
photo, mostly along the flight path, which is several pixels. The cause is not
proven (a delay between photo and scan fits two flights of three).

The correction is one sideways shift per flight (x and y in camera coordinates)
that moves the jumps in the laser's depth (roof edges, walls) onto edges in the
photos. It leaves every laser depth unchanged. It is deliberately not a rotation:
a rotation lines the photos up about as well, but it tilts the laser depths by up
to 0.3 m across the image, and scans from neighbouring photos then agree with
each other much worse (checked with lidar_pose_check.py).

No estimated depth enters, so the fit cannot favor one depth method over
another. It is fitted on two halves of the photos separately, then on all of
them, and written to <data>/laser_alignment.json, which eval_dense.py reads. If
the halves disagree, as they can where there are few buildings, no correction is
applied.
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from lidar_pose_check import calibration_for, camera_matrix_for  # noqa: E402

FILE = "laser_alignment.json"
LIMIT_M = 2.0        # half a second of flight; the highest flight needs 1.2 m
AGREE_M = 0.2        # how well the two halves must agree


def to_camera(points, R, t, shift=(0.0, 0.0, 0.0)):
    """Scanner frame to camera frame, then the sideways correction in metres."""
    return points @ R.T + t + np.asarray(shift, float)


def read_shift(data):
    path = pathlib.Path(data) / FILE
    return json.loads(path.read_text())["shift_m"] if path.exists() else (0.0, 0.0, 0.0)


def _project(X, K):
    return X[:, :2] / X[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]


def jump_pairs(X, K, width, height, min_jump=2.0, neighbours=8):
    """(near, far) laser points, side by side in the picture, at different depths.
    The photo edge should lie between them."""
    X = X[X[:, 2] > 1.0]
    pix = _project(X, K)
    margin = 0.02 * width
    inside = (pix > -margin).all(1) & (pix < [width + margin, height + margin]).all(1)
    X, pix = X[inside], pix[inside]
    if len(X) <= neighbours:
        return X[:0], X[:0]
    near = cKDTree(pix).query(pix, neighbours + 1)[1]
    z = X[:, 2]
    far = near[np.arange(len(z)), np.argmax(z[near], axis=1)]
    middle = 0.5 * (pix + pix[far])
    keep = 1.5 * LIMIT_M * K[0, 0] / z[:, None]       # farthest a point can move
    safe = (middle > keep).all(1) & (middle < np.array([width, height]) - keep).all(1)
    jump = safe & (z[far] - z > min_jump) & (np.linalg.norm(pix[far] - pix, axis=1) < width / 60)
    return X[jump], X[far[jump]]


def image_gradient(gray):
    """(H, W, 2) blurred intensity gradient, scaled so that every photo counts
    the same."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(1.0, gray.shape[1] / 800))
    grad = np.dstack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)])
    return grad / max(float(np.linalg.norm(grad, axis=2).mean()), 1e-9)


def alignment_score(shift, pairs, gradients, K):
    """How strongly the photo changes across the places where the laser says
    there is a depth jump: the mean of |gradient . direction from near to far|.
    Texture without a direction scores the same wherever the points land."""
    shift = np.asarray(shift, float)
    total, count = 0.0, 0
    for (near, far), grad in zip(pairs, gradients):
        if not len(near):
            continue
        h, w = grad.shape[:2]
        a, b = _project(near + shift, K), _project(far + shift, K)
        across = b - a
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
        q = np.rint(0.5 * (a + b)).astype(int)
        inside = (q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)
        total += float(np.abs((grad[q[inside, 1], q[inside, 0]] * across[inside]).sum(1)).sum())
        count += len(q)                       # a point pushed outside counts as zero
    return total / count if count else 0.0


def fit_shift(pairs, gradients, K, finest=0.02):
    """Shift (metres along camera x and y; z stays 0) that scores best: a coarse
    grid, then each axis in turn with a halving step. Never leaves +-LIMIT_M."""
    score = lambda v: alignment_score(v, pairs, gradients, K)
    grid = np.arange(-LIMIT_M, LIMIT_M + 1e-9, 0.25)
    shift = np.array(max(((x, y, 0.0) for x in grid for y in grid), key=score))
    best = score(shift)
    step = 0.125
    while step >= finest:
        moved = False
        for axis in (0, 1):
            for sign in (1, -1):
                trial = shift.copy()
                trial[axis] = np.clip(trial[axis] + sign * step, -LIMIT_M, LIMIT_M)
                value = score(trial)
                if value > best:
                    shift, best, moved = trial, value, True
                    break
        if not moved:
            step /= 2
    return shift, best


def trustworthy(shift, halves):
    """A fit is used only if both halves of the photos find the same shift and it
    is not near the search limit."""
    spread = np.abs(np.subtract(halves[0], halves[1]))[:2].max()
    return bool(spread <= AGREE_M and np.abs(shift).max() <= 0.75 * LIMIT_M)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    args = ap.parse_args()
    R, t = calibration_for(args.data.name)
    K = camera_matrix_for(args.data.name)
    pairs, gradients = [], []
    for photo in sorted((args.data / "images").glob("*.jpg")):
        scan = args.data / "lidar" / (photo.stem + ".txt")
        if not scan.exists():
            continue
        gray = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
        pairs.append(jump_pairs(to_camera(np.loadtxt(scan)[:, :3], R, t), K,
                                gray.shape[1], gray.shape[0]))
        gradients.append(image_gradient(gray))
    halves = [fit_shift(pairs[k::2], gradients[k::2], K)[0] for k in (0, 1)]
    shift, after = fit_shift(pairs, gradients, K)
    used = trustworthy(shift, halves)
    round3 = lambda v: [round(float(x), 3) for x in v]
    report = {
        "used": used,
        "shift_m": round3(shift if used else (0, 0, 0)),
        "fitted_shift_m": round3(shift),
        "halves_shift_m": [round3(h) for h in halves],
        "photos": len(pairs),
        "score_before": alignment_score((0, 0, 0), pairs, gradients, K),
        "score_after": after,
    }
    (args.data / FILE).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
