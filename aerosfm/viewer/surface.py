"""A 2.5D surface (height field) from a dense point cloud, for the viewer.

Aerial data sees each place from above, so the surface is a grid of heights. Steps:
  1. drop height and position outliers (0.05 and 99.95 percent),
  2. take the median height and the mean colour of the points in each cell,
  3. remove isolated cells and thinly supported spikes,
  4. fill small holes by normalised convolution, leave big holes open,
  5. smooth heights with an edge preserving filter, so roofs and ground stay flat but
     walls and kerbs stay sharp,
  6. smooth colours lightly.
The viewer turns the grid into triangles, so only heights and colours travel in the file.
"""
import cv2
import numpy as np
from scipy import ndimage


def choose_cell(points_xy, max_cells, min_points):
    """Cell size so that an occupied cell holds about min_points points, but never more
    than max_cells cells cover the bounding box."""
    lo, hi = points_xy.min(0), points_xy.max(0)
    area = max(float((hi[0] - lo[0]) * (hi[1] - lo[1])), 1e-9)
    dense = np.sqrt(min_points * area / max(len(points_xy), 1))
    return float(max(dense, np.sqrt(area / max_cells)))


def _blur_fill(values, mask, sigma):
    """Normalised convolution: average of the known neighbours, for every cell."""
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(np.where(mask[..., None] if values.ndim == 3 else mask, values, 0).astype(np.float32),
                           (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    den = den[..., None] if values.ndim == 3 else den
    return num / np.maximum(den, 1e-6), den


def build_heightfield(points, colors, max_cells=400_000, min_points=3, fill_cells=6,
                      min_component=30, smooth=True, cell=None):
    """points (n, 3) float, colors (n, 3) uint8 -> dict with a grid of heights.

    Returns None when there are too few points. Heights are NaN where there is no surface.
    Keys: nx, ny, x0, y0 (centre of cell 0,0), cell, z (ny, nx) float32, rgb (ny, nx, 3) uint8,
    stats."""
    points = np.asarray(points, np.float64)
    if len(points) < 100:
        return None
    lo = np.percentile(points, 0.05, axis=0)
    hi = np.percentile(points, 99.95, axis=0)
    keep = np.all((points >= lo) & (points <= hi), axis=1)
    pts, cols = points[keep], np.asarray(colors)[keep]
    cell = float(cell) if cell else choose_cell(pts[:, :2], max_cells, min_points)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    nx = int((pts[:, 0].max() - x0) / cell) + 1
    ny = int((pts[:, 1].max() - y0) / cell) + 1
    ix = ((pts[:, 0] - x0) / cell).astype(np.int64)
    iy = ((pts[:, 1] - y0) / cell).astype(np.int64)
    key = iy * nx + ix
    order = np.lexsort((pts[:, 2], key))
    key, zs, cols = key[order], pts[order, 2], cols[order].astype(np.float32)
    cells, start, count = np.unique(key, return_index=True, return_counts=True)
    z = np.full(nx * ny, np.nan, np.float32)
    z[cells] = zs[start + (count - 1) // 2]                         # median height
    rgb = np.zeros((nx * ny, 3), np.float32)
    rgb[cells] = np.add.reduceat(cols, start, axis=0) / count[:, None]
    cnt = np.zeros(nx * ny, np.int32)
    cnt[cells] = count
    z, rgb, cnt = z.reshape(ny, nx), rgb.reshape(ny, nx, 3), cnt.reshape(ny, nx)
    valid = ~np.isnan(z)
    stats = {"cells_with_points": int(valid.sum())}

    # isolated bits of surface
    if min_component > 1:
        n, labels, info, _ = cv2.connectedComponentsWithStats(valid.astype(np.uint8), connectivity=8)
        small = np.flatnonzero(info[:, cv2.CC_STAT_AREA] < min_component)
        small = small[small != 0]
        drop = np.isin(labels, small) & valid
        valid &= ~drop
        stats["removed_isolated"] = int(drop.sum())

    # thinly supported spikes: few points, far from the local median
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = np.where(valid, z, z[tuple(nearest)]).astype(np.float32)
    local = cv2.medianBlur(filled, 5)
    thresh = max(5 * cell, 0.5)
    spike = valid & (cnt <= 2) & (np.abs(z - local) > thresh)
    valid &= ~spike
    stats["removed_spikes"] = int(spike.sum())

    # small holes
    if fill_cells > 0:
        near = ndimage.distance_transform_edt(~valid) <= fill_cells
        sigma = max(1.0, fill_cells / 2)
        fz, den = _blur_fill(np.nan_to_num(z), valid, sigma)
        fc, _ = _blur_fill(rgb, valid, sigma)
        hole = ~valid & near & (den > 0.12)                          # only if well supported
        z = np.where(hole, fz, z)
        rgb = np.where(hole[..., None], fc, rgb)
        stats["filled_cells"] = int(hole.sum())
        valid |= hole
    z = np.where(valid, z, np.nan).astype(np.float32)

    if smooth and valid.any():
        nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        base = np.where(valid, z, z[tuple(nearest)]).astype(np.float32)
        sm = cv2.bilateralFilter(base, 5, max(0.5, 3 * cell), 2.0)
        z = np.where(valid, sm, np.nan).astype(np.float32)
        smoothed, _ = _blur_fill(rgb, valid, 0.8)
        rgb = np.where(valid[..., None], smoothed, rgb)
    rgb8 = np.clip(np.where(valid[..., None], rgb, 0), 0, 255).astype(np.uint8)
    stats["valid_cells"] = int(valid.sum())
    stats["points_used"] = int(len(pts))
    return {"nx": nx, "ny": ny, "x0": float(x0), "y0": float(y0), "cell": cell, "z": z, "rgb": rgb8,
            "stats": stats}


def triangles(field):
    """Number of triangles the viewer will make (a quad is two)."""
    v = ~np.isnan(field["z"])
    quads = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    return int(2 * quads.sum())
