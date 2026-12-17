#!/usr/bin/env python3
"""Render a synthetic survey flight (video + DJI style SRT), run the whole
pipeline on it, and compare the dense cloud with the true surfaces.

    python examples/flight_demo.py --out demo/
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ziggurat_sfm import cli, geodesy, synthetic  # noqa: E402

W, H, FPS, ALTITUDE = 640, 480, 10, 50.0
# Optical centre deliberately off the image middle, as on real cameras.
K = np.array([[560.0, 0, W / 2 + 18], [0, 560.0, H / 2 + 10], [0, 0, 1]])
ORIGIN = (37.5200, -122.0400, 10.0)          # lat, lon, ground altitude


def flight_path(length=56.0, spacing=16.0, lines=3, step=1.6, turn_frames=14):
    """[(R, C)] back and forth, turning the drone around between lines."""
    poses = []
    for line in range(lines):
        y = (line - (lines - 1) / 2) * spacing
        xs = np.arange(-length / 2, length / 2 + 1e-9, step)
        xs = xs if line % 2 == 0 else xs[::-1]
        yaw = np.pi * (line % 2)
        poses += [(x, y, yaw) for x in xs]
        if line + 1 < lines:
            for a in np.linspace(0, 1, turn_frames + 2)[1:-1]:
                poses.append((xs[-1], y + a * spacing, yaw + np.pi * a))
    out = []
    for x, y, yaw in poses:
        C = np.array([x, y, ALTITUDE])
        up = (-np.sin(yaw), np.cos(yaw), 0.0)
        out.append((synthetic.look_at(C, [x, y, 0.0], up), C))
    return out


def enu_to_llh(p):
    """Inverse of geodesy.geodetic_to_enu for the few hundred meters used here."""
    llh = np.array(ORIGIN, float)
    for _ in range(3):
        err = p - geodesy.geodetic_to_enu(*llh, ORIGIN)
        llh += [err[1] / 111_000.0, err[0] / (111_000.0 * np.cos(np.radians(ORIGIN[0]))), err[2]]
    return llh


def stamp(seconds):
    ms = int(round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def render_flight(out):
    faces = synthetic.make_scene(seed=4)
    poses = flight_path()
    video = cv2.VideoWriter(str(out / "flight.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    video.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    rng = np.random.default_rng(11)
    bias = rng.normal(0, [0.3, 0.3, 0.6])
    blocks = []
    for i, (R, C) in enumerate(poses):
        image, _ = synthetic.render(faces, K, R, C, W, H)
        video.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        lat, lon, alt = enu_to_llh(C + bias + rng.normal(0, [0.2, 0.2, 0.4]))
        blocks.append(f"{i + 1}\n{stamp(i / FPS)} --> {stamp((i + 1) / FPS)}\n"
                      f"[latitude: {lat:.8f}] [longitude: {lon:.8f}] [altitude: {alt:.3f}]\n")
    video.release()
    (out / "flight.srt").write_text("\n".join(blocks))
    return faces, poses


def true_height(faces, xy):
    """Height of the highest horizontal surface (ground or roof) under xy."""
    z = np.zeros(len(xy))
    for corner, u, v, _ in faces:
        if u[2] or v[2]:
            continue                            # a wall
        inside = ((xy[:, 0] >= corner[0]) & (xy[:, 0] <= corner[0] + u[0])
                  & (xy[:, 1] >= corner[1]) & (xy[:, 1] <= corner[1] + v[1]))
        z[inside] = np.maximum(z[inside], corner[2])
    return z


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("demo"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    faces, poses = render_flight(args.out)
    print(f"[demo] rendered {len(poses)} video frames")
    result = args.out / "result"
    code = cli.main([str(args.out / "flight.avi"), "--srt", str(args.out / "flight.srt"),
                     "--out", str(result), "--gps-sigma", "0.5", "1.0",
                     "--hfov", f"{np.degrees(2 * np.arctan(W / 2 / K[0, 0])):.2f}",
                     "--dense", "--dense-size", "640", "--undistort"])
    if code:
        return code

    report = json.loads((result / "sfm" / "report.json").read_text())
    from plyfile import PlyData
    v = PlyData.read(str(result / "map" / "dense.ply"))["vertex"]
    points = np.stack([v["x"], v["y"], v["z"]], axis=1)
    # The map is in ENU meters about the first frame's GPS fix.
    meta = json.loads((result / "map" / "products.json").read_text())
    points = points + geodesy.geodetic_to_enu(*meta["origin_lat_lon_alt"], ORIGIN)
    signed = points[:, 2] - true_height(faces, points[:, :2])
    # A constant vertical offset is the error of the GPS itself. The spread
    # about it is what the reconstruction is responsible for.
    offset = float(np.median(signed))
    shape = np.abs(signed - offset)
    summary = {
        "frames_used": report["images"],
        "registered": report["registered"],
        "optical_centre_solved": report["principal_point_refined"],
        "dense_points": int(len(points)),
        "gps_height_offset_m": offset,
        "shape_error_median_m": float(np.median(shape)),
        "shape_within_0.5m": float(np.mean(shape < 0.5)),
    }
    (args.out / "demo_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
