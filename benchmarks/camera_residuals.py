"""Patterns left in the reprojection errors of a finished model, and how far the
focal length follows the optical centre.

    python benchmarks/camera_residuals.py runs/AMtown01/ziggurat_sfm/sparse

Random matching noise averages out over many points; whatever is left in the
mean error at a given place in the image is something the camera model does
not describe. The report gives:

- the share of the error explained by image position (any smooth pattern) and
  by distance from the centre alone (a lens effect),
- the mean radial error against that distance,
- how much tangential lens terms, a higher radial term and a rolling shutter
  like row shift explain, from a least squares fit,
- the percent change of focal length per pixel of optical centre error
  (ziggurat_sfm.focal_check.centre_pull).
"""
import argparse
import pathlib
import sys

import numpy as np
import pycolmap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ziggurat_sfm import focal_check  # noqa: E402


def residual_rows(rec):
    """(N, 7): x, y, error x, error y (observed minus predicted, pixels), depth,
    and the camera frame motion (x, y) between the image's neighbours in name
    order, for every observation."""
    cam = next(iter(rec.cameras.values()))
    ids = sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name)
    centres = {i: rec.image(i).projection_center() for i in ids}
    rows = []
    for k, i in enumerate(ids):
        im = rec.image(i)
        R = im.cam_from_world().rotation.matrix()
        before, after = ids[max(k - 1, 0)], ids[min(k + 1, len(ids) - 1)]
        motion = R @ (centres[after] - centres[before])
        seen = [p for p in im.points2D if p.has_point3D()]
        if not seen:
            continue
        xy = np.array([p.xy for p in seen])
        X = np.array([rec.point3D(p.point3D_id).xyz for p in seen])
        xc = (X - centres[i]) @ R.T
        uv = np.asarray(cam.img_from_cam(xc))
        rows.append(np.c_[xy, xy - uv, xc[:, 2], np.tile(motion[:2], (len(seen), 1))])
    return np.concatenate(rows)


def explained(values, keys):
    """Percent of the variance of values explained by the mean within each key."""
    keys = np.asarray(keys, int)
    mean = np.bincount(keys, values) / np.maximum(np.bincount(keys), 1)
    rest = values - mean[keys]
    total = ((values - values.mean()) ** 2).sum()
    return float(100 * (1 - (rest ** 2).sum() / total)) if total > 0 else 0.0


def radial_profile(rows, centre, step=40.0, min_count=200):
    """(radii, mean radial error) in bins of step pixels around centre."""
    x, y, dx, dy = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    r = np.hypot(x - centre[0], y - centre[1])
    radial = (dx * (x - centre[0]) + dy * (y - centre[1])) / np.maximum(r, 1e-9)
    b = (r // step).astype(int)
    n = np.bincount(b)
    mean = np.bincount(b, radial) / np.maximum(n, 1)
    keep = n >= min_count
    return (np.flatnonzero(keep) + 0.5) * step, mean[keep]


def pattern_shares(rows, size, centre, cells=48):
    """Percent of error variance explained by image position and by radius."""
    x, y, dx, dy = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    gx = np.minimum((x / size[0] * cells).astype(int), cells - 1)
    gy = np.minimum((y / size[1] * cells).astype(int), cells - 1)
    grid = gy * cells + gx
    r = np.hypot(x - centre[0], y - centre[1])
    ring = (r // 40).astype(int)
    both = np.r_[dx, dy]
    radial = (dx * (x - centre[0]) + dy * (y - centre[1])) / np.maximum(r, 1e-9)
    tangential = (-dx * (y - centre[1]) + dy * (x - centre[0])) / np.maximum(r, 1e-9)
    return {"position": explained(both, np.r_[grid, grid + cells * cells]),
            "radius_radial_part": explained(radial, ring),
            "radius_tangential_part": explained(tangential, ring)}


def parametric_fit(rows, cam):
    """Least squares fit of tangential terms p1, p2, a radial r^6 term k3 and a
    rolling shutter readout fraction to the errors. Returns (terms, percent of
    error power explained)."""
    f, cx, cy = cam.params[0], cam.params[1], cam.params[2]
    x, y, dx, dy, z, vx, vy = rows.T
    xn, yn = (x - cx) / f, (y - cy) / f
    r2 = xn ** 2 + yn ** 2
    n = len(rows)
    A = np.zeros((2 * n, 5))
    A[:n, 0], A[n:, 0] = f * 2 * xn * yn, f * (r2 + 2 * yn ** 2)
    A[:n, 1], A[n:, 1] = f * (r2 + 2 * xn ** 2), f * 2 * xn * yn
    A[:n, 2], A[n:, 2] = f * xn * r2 ** 3, f * yn * r2 ** 3
    row = (y - cam.height / 2) / cam.height
    A[:n, 3], A[n:, 3] = -f * vx / z * row, -f * vy / z * row
    A[:, 4] = 1.0
    b = np.r_[dx, dy]
    terms, *_ = np.linalg.lstsq(A, b, rcond=None)
    share = 100 * (1 - ((b - A @ terms) ** 2).sum() / (b ** 2).sum())
    return dict(zip(("p1", "p2", "k3", "readout"), terms[:4])), float(share)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--gps-sigma", type=float, nargs=2, default=(2.0, 4.0))
    args = ap.parse_args()
    rec = pycolmap.Reconstruction(str(args.model))
    cam = next(iter(rec.cameras.values()))
    rows = residual_rows(rec)
    centre = cam.params[1:3]
    print(f"{len(rows)} observations, error rms "
          f"{np.sqrt((rows[:, 2] ** 2 + rows[:, 3] ** 2).mean()):.3f} px")
    shares = pattern_shares(rows, (cam.width, cam.height), centre)
    print("explained by image position %.1f%%; radial part by radius %.1f%%, "
          "tangential part by radius %.1f%%" % (shares["position"], shares["radius_radial_part"],
                                                shares["radius_tangential_part"]))
    radii, mean = radial_profile(rows, centre)
    print("mean radial error by radius (px):")
    for r, m in zip(radii, mean):
        print(f"  {r:6.0f}  {m:+.2f}")
    terms, share = parametric_fit(rows, cam)
    print("tangential, r^6 and rolling shutter terms explain %.1f%%: %s" % (
        share, ", ".join(f"{k} {v:+.5f}" for k, v in terms.items())))
    pull = focal_check.centre_pull(rec, gps_sigma=tuple(args.gps_sigma))
    if pull is not None:
        print("focal length follows the optical centre: %+.3f%% per pixel in x, %+.3f%% in y"
              % tuple(pull))


if __name__ == "__main__":
    main()
