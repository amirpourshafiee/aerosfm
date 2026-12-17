"""Can cast shadows measure the vertical scale of a reconstruction?

    python benchmarks/shadow_scale.py data/AMtown01 runs/AMtown01/ziggurat_sfm/sparse runs/dense

Needs a georeferenced sparse model and the height map made from it (eval_dense.py
or `ziggurat-sfm --dense`). --stretch multiplies all heights by a known factor first:
if the estimate does not drop by the same factor, it is not measuring anything.
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ziggurat_sfm import shadows, telemetry  # noqa: E402


def load_map(folder):
    folder = pathlib.Path(folder)
    dsm = cv2.imread(str(folder / "dsm.tif"), cv2.IMREAD_UNCHANGED)
    cell, _, _, _, x, y = map(float, (folder / "dsm.tfw").read_text().split())
    return dsm, cell, (x - cell / 2, y + cell / 2)


def vegetation(folder, grow=3):
    """Cells that look green in the orthophoto. Tree crowns cast ragged shadows."""
    ortho = cv2.imread(str(pathlib.Path(folder) / "ortho.png")).astype(np.int16)
    green = (2 * ortho[..., 1] - ortho[..., 2] - ortho[..., 0]) > 18
    return cv2.dilate(green.astype(np.uint8), np.ones((grow, grow))) > 0


def flight_sun(data):
    """Sun position at the middle of the flight, from its own timestamps and GPS."""
    stamps = sorted(float(p.stem) for p in (pathlib.Path(data) / "images").iterdir())
    middle = stamps[len(stamps) // 2]
    track = telemetry.read_csv_track(pathlib.Path(data) / "rtk.csv", time_col="headerstamp")
    lat, lon, _ = telemetry.interpolate_track(track, [middle])[0]
    return shadows.sun_position(middle, lat, lon)


def estimate(rec, dsm, cell, west_north, image_dir, azimuth, elevation, stretch=1.0,
             skip=None):
    """Returns (fit or None, edges). stretch scales heights about the median."""
    base = np.nanmedian(dsm)
    scaled = (base + stretch * (dsm - base)).astype(np.float32)
    edges = shadows.casters(scaled, cell, west_north, azimuth, elevation, skip=skip)
    # The photos are sampled with the unstretched model: only the height map is
    # being tested, so put the ground back where the cameras think it is.
    edges["ground"] = base + (edges["ground"] - base) / stretch
    # Likewise the heights used to aim at the photos.
    true_edges = dict(edges, height=edges["height"] / stretch)
    edges["observed"] = shadows.measure(true_edges, shadows.ImageSampler(rec, image_dir))
    return shadows.fit_scale(edges["observed"], edges["height"], elevation,
                             edges["xy"]), edges


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("maps", type=pathlib.Path)
    ap.add_argument("--stretch", type=float, nargs="+", default=[1.0])
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    rec = pycolmap.Reconstruction(str(args.model))
    dsm, cell, west_north = load_map(args.maps)
    azimuth, elevation = flight_sun(args.data)
    report = {"sun_azimuth_deg": azimuth, "sun_elevation_deg": elevation, "stretch": {}}
    print(f"sun azimuth {azimuth:.1f} elevation {elevation:.1f}")
    skip = vegetation(args.maps)
    for stretch in args.stretch:
        fit, edges = estimate(rec, dsm, cell, west_north, args.data / "images",
                              azimuth, elevation, stretch, skip)
        report["stretch"][str(stretch)] = fit
        print(f"stretch {stretch}: {len(edges['predicted'])} roof edge cells,", fit, flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
