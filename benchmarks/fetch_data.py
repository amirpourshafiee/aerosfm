"""Fetch deterministic drone benchmark subsets from UAVScenes.

UAVScenes (ICCV 2025) is licensed CC BY-NC-SA 4.0 (academic use). This script
downloads only the frames needed, using HTTP range requests on the remote zip.
The data is never committed to this repository.

Selection rule (same for every scene, so held-out scenes are not hand picked):
walk the trajectory in time order, keep a frame every SPACING meters of travel,
then take the N kept frames closest to the median camera position.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
from remotezip import RemoteZip

URL = "https://huggingface.co/datasets/sijieaaa/UAVScenes/resolve/main/interval5_CAM_LIDAR.zip"


def select_frames(entries, available, n_frames, spacing):
    entries = sorted((e for e in entries if e["OriginalImageName"] in available),
                     key=lambda e: float(e["OriginalImageName"][:-4]))
    kept, last = [], None
    for e in entries:
        c = np.array(e["T4x4"])[:3, 3]
        if last is None or np.linalg.norm(c - last) >= spacing:
            kept.append(e)
            last = c
    centers = np.array([np.array(e["T4x4"])[:3, 3] for e in kept])
    mid = np.median(centers[:, :2], axis=0)
    order = np.argsort(np.linalg.norm(centers[:, :2] - mid, axis=1))[:n_frames]
    return [kept[i] for i in sorted(order)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--spacing", type=float, default=15.0)
    args = ap.parse_args()

    with RemoteZip(URL) as z:
        names = z.namelist()
        for scene in args.scenes:
            root = f"interval5_CAM_LIDAR/interval5_{scene}/"
            out = args.out / scene
            (out / "images").mkdir(parents=True, exist_ok=True)
            (out / "lidar").mkdir(parents=True, exist_ok=True)
            entries = json.loads(z.read(root + "sampleinfos_interpolated.json"))
            (out / "rtk.csv").write_bytes(z.read(root + "rtk_positions_raw.csv"))
            images = {n.rsplit("/", 1)[1]: n for n in names
                      if n.startswith(root + "interval5_CAM/") and n.endswith(".jpg")}
            lidar = {n.rsplit("/", 1)[1].split("_lidar")[0][len("image"):]: n
                     for n in names
                     if n.startswith(root + "interval5_LIDAR/") and n.endswith(".txt")}
            chosen = select_frames(entries, set(images), args.frames, args.spacing)
            (out / "reference.json").write_text(json.dumps(chosen))
            for i, e in enumerate(chosen):
                name = e["OriginalImageName"]
                # File names come from a remote archive: keep the basename only.
                safe = pathlib.PurePosixPath(name).name
                dst = out / "images" / safe
                if not dst.exists():
                    dst.write_bytes(z.read(images[name]))
                stamp = safe[:-4]
                ldst = out / "lidar" / (stamp + ".txt")
                if stamp in lidar and not ldst.exists():
                    ldst.write_bytes(z.read(lidar[stamp]))
                if i % 20 == 0:
                    print(scene, i, "/", len(chosen), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
