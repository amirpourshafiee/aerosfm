"""Judge camera poses with the drone's laser scans instead of reference poses.

    python benchmarks/lidar_pose_check.py data/AMtown01 runs/AMtown01

LiDAR (Light Detection And Ranging) is the laser scanner on the drone. Each photo
has its own scan, measured in the scanner's frame. For two overlapping photos the
scan of the first is moved into the second camera using only the relative pose
being tested. If that pose is right, the two scans lie on the same surfaces.

No image, lens model or feature match enters the comparison, so it can judge the
reference poses too. What it does share with every pose source is the dataset's
scanner to camera calibration; an error there sets a floor under all numbers.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ziggurat_sfm import mapping  # noqa: E402

# Scanner to camera (X_cam = R @ X_lidar + t), from calibration_results.py of
# github.com/sijieaaa/UAVScenes, which takes them from MARS-LVIG.
CALIBRATION = {
    "AMtown": ([[0.00298088, -0.999728, -0.0231416],
                [-0.00504636, 0.0231263, -0.99972],
                [0.999983, 0.00309683, -0.00497605]],
               [0.0025563, 0.0567484, -0.0512149]),
    "AMvalley": ([[0.00298068, -0.999735, -0.0231428],
                  [-0.00504595, 0.023132, -0.99974],
                  [0.999985, 0.00309701, -0.00497598]],
                 [-0.0025563, 0.0567484, -0.0512149]),
    "HKisland": ([[0.00352762, -0.999765, -0.0213775],
                  [-0.0111803, 0.0213369, -0.99971],
                  [0.999931, 0.00376561, -0.0111025]],
                 [-0.0025563, 0.0470454, -0.0513375]),
}

# Camera matrix (fx, fy, cx, cy) that each scanner calibration was made with, from
# the same file. The dataset's photos are already undistorted, so the lens terms
# listed there are not applied. Projecting scans with the matrix of the dataset's
# 3D map instead puts them many pixels off.
CAMERA = {
    "AMtown": (1453.72, 1453.28, 1172.18, 1041.78),
    "AMvalley": (1453.88, 1452.85, 1182.53, 1045.82),
    "HKisland": (1444.43, 1444.34, 1177.8, 1043.6),
}


def camera_matrix_for(scene):
    for prefix, (fx, fy, cx, cy) in CAMERA.items():
        if scene.startswith(prefix):
            return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    raise ValueError(f"no scanner calibration for scene {scene}")


def calibration_for(scene):
    for prefix, (R, t) in CALIBRATION.items():
        if scene.startswith(prefix):
            return np.array(R), np.array(t)
    raise ValueError(f"no scanner calibration for scene {scene}")


def surface_normals(cloud, tree, k=12):
    _, idx = tree.query(cloud, k=k)
    near = cloud[idx] - cloud[idx].mean(axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(near.transpose(0, 2, 1) @ near)
    return vectors[:, :, 0]                      # direction of least spread


class Scan:
    """One laser scan in its camera's frame, ready to be compared against."""

    def __init__(self, points):
        self.points = points[points[:, 2] > 1.0]
        self.tree = cKDTree(self.points)
        self.normals = surface_normals(self.points, self.tree)
        ray = self.points[:, :2] / self.points[:, 2:]
        self.low = np.percentile(ray, 2, axis=0)
        self.high = np.percentile(ray, 98, axis=0)


def pair_distance(source, target, pose_i, pose_j, samples=3000, reach=8.0):
    """Median point to surface distance in meters, or None without overlap.

    pose: (R_camera_from_world, center)."""
    (Ri, Ci), (Rj, Cj) = pose_i, pose_j
    step = max(1, len(source.points) // samples)
    X = source.points[::step] @ (Rj @ Ri.T).T + Rj @ (Ci - Cj)
    X = X[X[:, 2] > 1.0]
    ray = X[:, :2] / X[:, 2:]
    X = X[((ray > target.low) & (ray < target.high)).all(axis=1)]
    if len(X) < 200:
        return None
    dist, idx = target.tree.query(X, distance_upper_bound=reach)
    hit = np.isfinite(dist)
    if hit.sum() < 200:
        return None
    offset = X[hit] - target.points[idx[hit]]
    return float(np.median(np.abs(np.sum(offset * target.normals[idx[hit]], axis=1))))


def overlapping_pairs(poses, max_distance=40.0, turn_deg=60.0):
    """[(a, b, turned)] for cameras close together. turned: the two images are
    rotated against each other, as on neighbouring flight lines. That is where
    a tilt error shows; between equally turned cameras it cancels."""
    names = sorted(poses)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.linalg.norm(poses[a][1] - poses[b][1]) > max_distance:
                continue
            cos = np.clip(poses[a][0][0] @ poses[b][0][0], -1, 1)
            out.append((a, b, bool(np.degrees(np.arccos(cos)) > turn_deg)))
    return out


def standard_pairs(poses, scans, names, per_kind=500, seed=0):
    """The pair list every pose source is judged on. Opposing flight lines sit
    far apart, so the distance limit follows the height above ground. Returns
    (pairs, depth)."""
    depth = float(np.median([np.median(scans[n].points[:, 2]) for n in names]))
    pairs = overlapping_pairs({n: poses[n] for n in names}, max_distance=1.2 * depth)
    rng = np.random.default_rng(seed)
    out = []
    for turned in (False, True):
        kind = [p for p in pairs if p[2] == turned]
        keep = sorted(rng.choice(len(kind), min(per_kind, len(kind)), replace=False))
        out += [kind[i] for i in keep]
    return out, depth


def tilted(poses, degrees, depth):
    """Every camera tipped about its own x axis while still looking at the same
    ground point. A known error, to show how sensitive the check is."""
    turn = Rotation.from_euler("x", degrees, degrees=True).as_matrix()
    out = {}
    for name, (R, C) in poses.items():
        target = C + depth * R[2]                # point on the optical axis
        R2 = turn @ R
        out[name] = (R2, target - depth * R2[2])
    return out


def check(scans, poses, pairs):
    """Summary of pair distances, split into equally turned and turned pairs."""
    rows = {"same": [], "turned": []}
    for a, b, turned in pairs:
        d = pair_distance(scans[a], scans[b], poses[a], poses[b])
        if d is not None:
            rows["turned" if turned else "same"].append(d)
    return {key: {"pairs": len(v), "median_m": float(np.median(v)) if v else None,
                  "p90_m": float(np.percentile(v, 90)) if v else None}
            for key, v in rows.items()}


def depth_ratio(rec, scans, max_px=3.0, min_points=50):
    """Reconstructed depth divided by laser depth at the same pixel, median over
    images. Above 1 means the model places the ground too far away, which for a
    near straight down flight mostly means the focal length is too long.

    rec must already be in meters. None when nothing overlaps."""
    ratios = []
    for image_id in rec.reg_image_ids():
        im = rec.image(image_id)
        if im.name not in scans:
            continue
        seen = [p for p in im.points2D if p.has_point3D()]
        if not seen:
            continue
        xyz = np.array([rec.point3D(p.point3D_id).xyz for p in seen])
        pose = im.cam_from_world().matrix()
        depth = xyz @ pose[2, :3] + pose[2, 3]
        laser = scans[im.name].points
        pixels = np.asarray(rec.camera(im.camera_id).img_from_cam(laser))
        usable = np.isfinite(pixels).all(axis=1)
        distance, index = cKDTree(pixels[usable]).query(
            np.array([p.xy for p in seen]), distance_upper_bound=max_px)
        hit = np.isfinite(distance)
        if hit.sum() >= min_points:
            ratios.append(np.median(depth[hit] / laser[usable][index[hit], 2]))
    return float(np.median(ratios)) if ratios else None


def load_scans(data, names):
    R, t = calibration_for(data.name)
    return {n: Scan(np.loadtxt(data / "lidar" / (pathlib.Path(n).stem + ".txt"))[:, :3] @ R.T + t)
            for n in names}


def best_model(folder):
    """The largest model COLMAP wrote under folder (0, 1, ...) or in folder itself."""
    folder = pathlib.Path(folder)
    found = [d for d in [folder, *sorted(folder.glob("[0-9]*"))]
             if (d / "images.bin").exists()]
    if not found:
        return None
    return max((pycolmap.Reconstruction(str(d)) for d in found),
               key=lambda rec: rec.num_reg_images())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("run", type=pathlib.Path, help="output folder of run_benchmark.py")
    args = ap.parse_args()

    from run_benchmark import load_scene
    _, _, reference, gps, _ = load_scene(args.data)
    sources, models = {"reference": reference}, {}
    for label, folder in (("radial", args.run / "ziggurat_sfm" / "sparse"),
                          ("tangential", args.run / "sensitivity" / "tangential" / "final"),
                          ("colmap_stock", args.run / "colmap"),
                          ("colmap_tuned", args.run / "colmap_gps_tuned")):
        rec = best_model(folder)
        if rec is not None:
            mapping.georeference(rec, gps)      # stock models have no GPS frame yet
            sources[label], models[label] = mapping.camera_poses(rec), rec
    names = sorted(set.intersection(*(set(p) for p in sources.values())))
    scans = load_scans(args.data, names)
    pairs, depth = standard_pairs(reference, scans, names)
    for degrees in (-1.0, -0.3, 0.3, 1.0):      # both ways, to find the floor
        sources[f"reference_tilted_{degrees}deg"] = tilted(reference, degrees, depth)

    report = {"images": len(names), "depth_m": depth, "sources": {}}
    for label, poses in sources.items():
        report["sources"][label] = check(scans, poses, pairs)
        if label in models:
            report["sources"][label]["depth_ratio"] = depth_ratio(models[label], scans)
        print(label, report["sources"][label], flush=True)
    out = args.run / "lidar_pose_check.json"
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
