"""Compare dense depth with the drone's own LiDAR (Light Detection And Ranging).

    python benchmarks/eval_dense.py data/AMtown01 runs/AMtown01/ziggurat_sfm/sparse --out runs/dense
    python benchmarks/eval_dense.py ... --every 8 --prior     # depth prior on/off test

Scanner calibration and camera matrix come from lidar_pose_check.py. Run
align_laser.py on the scene first; without it the scans sit a few pixels off the
photos and roof edges score far worse than they are.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pycolmap
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from align_laser import read_shift, to_camera  # noqa: E402
from lidar_pose_check import calibration_for, camera_matrix_for  # noqa: E402

from ziggurat_sfm import products  # noqa: E402
from ziggurat_sfm.dense import mvs  # noqa: E402

def lidar_in_view(X, K_image, cam, view):
    """Project laser points into an undistorted dense view.

    X: (N, 3) points in the camera frame. K_image: intrinsics of the stored photo.
    cam: the reconstructed pycolmap camera. Returns (u, v, z) for points that
    land inside the view."""
    X = X[X[:, 2] > 1.0]
    pix = np.stack([K_image[0, 0] * X[:, 0] / X[:, 2] + K_image[0, 2],
                    K_image[1, 1] * X[:, 1] / X[:, 2] + K_image[1, 2]], 1)
    inside = (pix[:, 0] >= 0) & (pix[:, 1] >= 0) & (pix[:, 0] < cam.width) & (pix[:, 1] < cam.height)
    X, pix = X[inside], pix[inside]
    ray = np.asarray(cam.cam_from_img(pix))
    K = view["K"]
    u = np.floor(K[0, 0] * ray[:, 0] + K[0, 2]).astype(int)
    v = np.floor(K[1, 1] * ray[:, 1] + K[1, 2]).astype(int)
    h, w = view["gray"].shape
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    return u[inside], v[inside], X[inside, 2]


def depth_errors(pairs):
    """pairs: list of (ours, lidar[, near a depth jump]) arrays, ours 0 where we
    have nothing."""
    ours = np.concatenate([p[0] for p in pairs])
    truth = np.concatenate([p[1] for p in pairs])
    have = ours > 0
    if not have.any():
        return {"completeness": 0.0, "compared": 0}
    rel = (ours[have] - truth[have]) / truth[have]
    bias = float(np.median(rel))
    shape = np.abs(rel - bias)
    row = {
        "compared": int(have.sum()),
        "completeness": float(have.mean()),
        "depth_bias": bias,
        "median_abs_error_m": float(np.median(np.abs(ours[have] - truth[have]))),
        "median_abs_error_m_bias_removed": float(np.median(shape * truth[have])),
        "within_1pct_bias_removed": float(np.mean(shape < 0.01)),
        "within_3pct_bias_removed": float(np.mean(shape < 0.03)),
    }
    if all(len(p) > 2 for p in pairs):
        edge = np.concatenate([p[2] for p in pairs])[have]
        meters = shape * truth[have]
        if edge.any() and not edge.all():
            row["edge_share"] = float(edge.mean())
            row["edge_median_m"] = float(np.median(meters[edge]))
            row["edge_over_2m"] = float(np.mean(meters[edge] > 2))
            row["flat_median_m"] = float(np.median(meters[~edge]))
    return row


def near_jump(u, v, z, radius, jump=2.0):
    """Which laser points have another one within radius pixels at a depth at
    least jump meters different: roof edges, walls, tree outlines."""
    if not len(z):
        return np.zeros(0, bool)
    near = cKDTree(np.c_[u, v]).query_ball_point(np.c_[u, v], radius)
    return np.array([np.ptp(z[n]) > jump for n in near])


def compare(data, rec, views, depths):
    """depths: image_id -> depth array (0 = no value)."""
    R, t = calibration_for(data.name)
    K_image = camera_matrix_for(data.name)
    shift = read_shift(data)
    pairs = []
    for image_id, depth in depths.items():
        name = views[image_id]["name"]
        scan = data / "lidar" / (pathlib.Path(name).stem + ".txt")
        if not scan.exists():
            continue
        cam = rec.camera(rec.image(image_id).camera_id)
        X = to_camera(np.loadtxt(scan)[:, :3], R, t, shift)
        u, v, z = lidar_in_view(X, K_image, cam, views[image_id])
        pairs.append((depth[v, u], z, near_jump(u, v, z, 6 * depth.shape[1] / 640)))
    return depth_errors(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--every", type=int, default=1, help="use every Nth view as reference")
    ap.add_argument("--prior", action="store_true", help="test with and without the depth prior")
    ap.add_argument("--single-pass", action="store_true",
                    help="skip the cross view check, to measure what it adds")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(str(args.model))
    images = args.data / "images"
    ids = sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name)[::args.every]
    report = {"size": args.size, "reference_views": len(ids)}

    if args.prior:
        from ziggurat_sfm.dense.prior import DepthPrior

        for label, prior in (("without_prior", None), ("with_prior", DepthPrior())):
            for iterations in (2, 4):
                start = time.time()
                views, maps = mvs.depth_maps(rec, images, args.size, prior=prior,
                                             image_ids=ids, iterations=iterations)
                row = compare(args.data, rec, views, {i: m["depth"] for i, m in maps.items()})
                row["seconds"] = time.time() - start
                report[f"{label}_{iterations}_iterations"] = row
                print(label, iterations, row, flush=True)
    else:
        start = time.time()
        views, maps = mvs.depth_maps(rec, images, args.size, image_ids=ids, log=print,
                                     geometric=not args.single_pass)
        report["raw"] = compare(args.data, rec, views, {i: m["depth"] for i, m in maps.items()})
        points, colors, masks = mvs.fuse(views, maps)
        report["seconds"] = time.time() - start
        fused = {i: np.where(masks[i], maps[i]["depth"], 0) for i in masks}
        report["cross_view_checked"] = compare(args.data, rec, views, fused)
        report["points"] = int(len(points))
        products.write_products(args.out, points, colors)
        print(json.dumps(report, indent=2))
    name = "prior.json" if args.prior else "dense.json"
    (args.out / name).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
