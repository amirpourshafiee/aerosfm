"""Map products: point cloud (PLY), DSM (Digital Surface Model) and
orthophoto, in the local East North Up frame. World files (.tfw, .pgw) let GIS
(Geographic Information System) tools place the rasters."""
import json
import pathlib

import cv2
import numpy as np


def write_ply(path, points, colors):
    dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data = np.empty(len(points), dtype)
    for k, name in enumerate(("x", "y", "z")):
        data[name] = points[:, k]
    for k, name in enumerate(("red", "green", "blue")):
        data[name] = colors[:, k]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              + "".join(f"property double {n}\n" for n in ("x", "y", "z"))
              + "".join(f"property uchar {n}\n" for n in ("red", "green", "blue"))
              + "end_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(data.tobytes())


def rasterize(points, colors, cell, fill=2):
    """Top surface height and color per grid cell. Row 0 is the north edge.
    Returns (dsm float32 with NaN holes, ortho BGR uint8, (west, north))."""
    west, north = points[:, 0].min(), points[:, 1].max()
    col = ((points[:, 0] - west) / cell).astype(int)
    row = ((north - points[:, 1]) / cell).astype(int)
    h, w = row.max() + 1, col.max() + 1
    order = np.argsort(points[:, 2], kind="stable")          # highest written last
    dsm = np.full((h, w), np.nan, np.float32)
    ortho = np.zeros((h, w, 3), np.uint8)
    dsm[row[order], col[order]] = points[order, 2]
    ortho[row[order], col[order]] = colors[order, ::-1]
    for _ in range(fill):                                    # close pinholes only
        hole = np.isnan(dsm)
        if not hole.any():
            break
        grown = cv2.dilate(np.where(hole, -1e9, dsm).astype(np.float32), np.ones((3, 3)))
        neighbors = cv2.boxFilter((~hole).astype(np.float32), -1, (3, 3), normalize=False)
        take = hole & (neighbors >= 5)
        dsm[take] = grown[take]
        ortho[take] = cv2.dilate(ortho, np.ones((3, 3)))[take]
    return dsm, ortho, (float(west), float(north))


def write_products(out_dir, points, colors, cell=None, origin=None):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_ply(out / "dense.ply", points, colors)
    if cell is None:
        span = np.ptp(points[:, :2], axis=0)
        cell = float(max(np.sqrt(span[0] * span[1] / max(len(points), 1)) * 1.2, 0.02))
    dsm, ortho, (west, north) = rasterize(points, colors, cell)
    cv2.imwrite(str(out / "dsm.tif"), dsm)
    cv2.imwrite(str(out / "ortho.png"), ortho)
    world = f"{cell}\n0\n0\n{-cell}\n{west + cell / 2}\n{north - cell / 2}\n"
    (out / "dsm.tfw").write_text(world)
    (out / "ortho.pgw").write_text(world)
    meta = {"cell_m": cell, "points": int(len(points)), "frame": "ENU meters",
            "origin_lat_lon_alt": origin}
    (out / "products.json").write_text(json.dumps(meta, indent=2))
    return meta
