"""Does each flight's laser shift follow the drone's motion?

The fitted laser shift (align_laser.py) is one sideways offset per flight in
camera coordinates. If the laser and the photos were stamped a fixed time dt
apart, the shift would be the drone's velocity in camera coordinates times dt,
plus a fixed offset that depends only on the sensor calibration (one per place).

    shift = -dt * v_camera + offset_place

On the nine UAVScenes flights one dt (about 0.11 s) and three place offsets fit
all eighteen shift numbers to 0.18 m rms. Every shift points against the flight
direction and grows with speed. A per photo version of the model was tested
too (scored on held out photos with image edges) and gave no gain, because
within a flight the speed barely changes, so the per flight shift is kept.

usage: python benchmarks/laser_motion.py data/AMtown01 data/AMtown02 ...
"""
import argparse
import csv
import json
import pathlib

import numpy as np


def rotation_between(A, B):
    """Rotation M (det +1) that best maps rows of B onto rows of A after
    removing their means: A - mean(A) ~= (B - mean(B)) @ M.T."""
    A, B = A - A.mean(0), B - B.mean(0)
    U, _, Wt = np.linalg.svd(A.T @ B)
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Wt)]) @ Wt


def camera_velocities(R_cw, centres, photo_times, track_times, track_xyz, step=0.2):
    """Velocity of each photo's camera in its own frame (m/s).

    R_cw, centres: camera to world rotations and camera centres of the photos in
    the map frame; track_*: a GPS track (times, metric xyz) in another frame. The
    map from track frame to map frame is fitted from the camera centres."""
    order = np.argsort(track_times)
    tt, P = np.asarray(track_times, float)[order], np.asarray(track_xyz, float)[order]
    at = lambda t: np.stack([np.interp(t, tt, P[:, k]) for k in range(3)], -1)
    M = rotation_between(np.asarray(centres, float), at(photo_times))
    V = (at(photo_times + step) - at(photo_times - step)) / (2 * step)
    return np.einsum("nji,nj->ni", np.asarray(R_cw, float), V @ M.T)


def fit_timing(shifts, velocities, groups):
    """Least squares fit of shift = -dt * v + offset[group] on the x and y
    components. shifts, velocities: (n, 2+) per flight; groups: label per flight.
    Returns dt, {group: offset (2,)}, residual norm per flight."""
    labels = sorted(set(groups))
    A, b = [], []
    for s, v, g in zip(shifts, velocities, groups):
        for ax in (0, 1):
            row = np.zeros(1 + 2 * len(labels))
            row[0] = -v[ax]
            row[1 + 2 * labels.index(g) + ax] = 1.0
            A.append(row)
            b.append(s[ax])
    A, b = np.array(A), np.array(b)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    residual = np.linalg.norm((A @ x - b).reshape(-1, 2), axis=1)
    offsets = {g: x[1 + 2 * k:3 + 2 * k] for k, g in enumerate(labels)}
    return float(x[0]), offsets, residual


def flight_velocity(data):
    """Median camera frame velocity of a UAVScenes flight folder."""
    ref = json.loads((data / "reference.json").read_text())
    T = np.array([e["T4x4"] for e in ref])                 # camera to world
    times = np.array([float(pathlib.Path(e["OriginalImageName"]).stem) for e in ref])
    rows = list(csv.DictReader(open(data / "rtk.csv")))
    track_t = np.array([float(r["headerstamp"]) for r in rows])
    track = np.array([[float(r["easting"]), float(r["northing"]), float(r["alt"])] for r in rows])
    return np.median(camera_velocities(T[:, :3, :3], T[:, :3, 3], times, track_t, track), axis=0)


def place(name):
    return name.rstrip("0123456789")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path, nargs="+")
    args = ap.parse_args()
    shifts, vels, groups = [], [], []
    for d in args.data:
        shifts.append(json.loads((d / "laser_alignment.json").read_text())["fitted_shift_m"])
        vels.append(flight_velocity(d))
        groups.append(place(d.name))
    dt, offsets, residual = fit_timing(np.array(shifts), np.array(vels), groups)
    print("time offset %.3f s" % -dt)
    for g, o in offsets.items():
        print("offset %-10s x %+.2f  y %+.2f m" % (g, o[0], o[1]))
    for d, s, v, r in zip(args.data, shifts, vels, residual):
        print("%-12s shift %+.2f %+.2f  speed %.1f m/s  residual %.2f m" % (
            d.name, s[0], s[1], np.linalg.norm(v[:2]), r))


if __name__ == "__main__":
    main()
