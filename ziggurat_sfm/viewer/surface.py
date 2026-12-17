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
                      min_component=30, smooth=True, cell=None, shapes=True):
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
    field = {"nx": nx, "ny": ny, "x0": float(x0), "y0": float(y0), "cell": cell, "z": z, "rgb": rgb8,
             "stats": stats}
    if shapes:
        stats["shapes"] = regularize_shapes(field)
    return field


def triangles(field):
    """Number of triangles the viewer will make (a quad is two)."""
    v = ~np.isnan(field["z"])
    quads = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    return int(2 * quads.sum())


# ---------------------------------------------------------------------------------------------
# Aerial shape prior
# ---------------------------------------------------------------------------------------------
def _fill_nan(z):
    ok = ~np.isnan(z)
    if ok.all() or not ok.any():
        return z.copy()
    idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return z[tuple(idx)]


def vegetation_mask(rgb, valid, threshold=0.04):
    """Green things (trees, grass, crops). Chromatic excess green, 2g - r - b on r+g+b."""
    c = rgb.astype(np.float32)
    s = np.maximum(c.sum(2), 1.0)
    exg = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / s
    exg = cv2.GaussianBlur(exg, (0, 0), 1.0)
    return valid & (exg > threshold)


def ground_level(z, cell, window_m=60.0):
    """Terrain under the objects: a grey opening (erode then dilate) wider than any building."""
    k = int(min(max(window_m / cell, 5), 151)) | 1
    zf = _fill_nan(z).astype(np.float32)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    dtm = cv2.dilate(cv2.erode(zf, kern), kern)
    return cv2.GaussianBlur(dtm, (0, 0), max(1.0, k / 6))


def _fit_plane(xs, ys, zs):
    """Robust plane z = a x + b y + c. Returns (coefficients, rms of inliers)."""
    keep = np.ones(len(zs), bool)
    for _ in range(4):
        A = np.c_[xs[keep], ys[keep], np.ones(keep.sum())]
        coef, *_ = np.linalg.lstsq(A, zs[keep], rcond=None)
        res = zs - (coef[0] * xs + coef[1] * ys + coef[2])
        mad = np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < max(3 * 1.4826 * mad, 0.25)
        if keep.sum() < 10:
            break
    return coef, float(np.sqrt(np.mean(res[keep] ** 2)))


def _snap_shape(contour, area):
    """Rotated rectangle, circle or simplified polygon, whichever the outline fits. Returns
    (kind, polygon points as float array) or None when the outline is none of them."""
    (cx, cy), (w, h), ang = cv2.minAreaRect(contour)
    rect_fill = area / max(w * h, 1e-6)
    (ox, oy), r = cv2.minEnclosingCircle(contour)
    circ_fill = area / max(np.pi * r * r, 1e-6)
    per = cv2.arcLength(contour, True)
    if circ_fill > 0.88 and rect_fill < 0.9 and min(w, h) / max(w, h, 1e-6) > 0.8:
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        return "circle", np.c_[ox + r * np.cos(t), oy + r * np.sin(t)]
    if rect_fill > 0.86:
        return "rectangle", cv2.boxPoints(((cx, cy), (w, h), ang))
    poly = cv2.approxPolyDP(contour, max(1.2, 0.025 * per), True)[:, 0, :].astype(np.float64)
    if 3 <= len(poly) <= 12:
        return "polygon", poly
    return None


def regularize_shapes(field, min_height=2.0, min_area_m2=20.0, min_iou=0.8, max_plane_rms=0.7,
                      veg_threshold=0.04):
    """Aerial prior: tall, non-green things are man made, with a flat or sloped top and a
    straight outline. Finds them, snaps their outline to a rectangle, circle or simple polygon,
    replaces the top by a fitted plane, and cuts what sticks out of the outline back to the
    ground. Every change is gated: if the snapped outline does not match the evidence (overlap
    below min_iou) or the top is not planar, the object is left as it was.

    Edits field in place; returns counts."""
    z, rgb, cell = field["z"], field["rgb"], field["cell"]
    valid = ~np.isnan(z)
    stats = {"objects": 0, "rectangles": 0, "circles": 0, "polygons": 0, "left_alone": 0, "flat_tops": 0}
    if not valid.any():
        return stats
    veg = vegetation_mask(rgb, valid, veg_threshold)
    dtm = ground_level(z, cell)
    ndsm = _fill_nan(z) - dtm
    cand = valid & ~veg & (ndsm > min_height)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, info, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    min_cells = max(8.0, min_area_m2 / (cell * cell))
    zsm = _fill_nan(z)
    ny, nx = z.shape
    new_z, new_rgb = z.copy(), rgb.copy()
    yy, xx = np.mgrid[0:ny, 0:nx]
    for lab in range(1, n):
        area = info[lab, cv2.CC_STAT_AREA]
        if area < min_cells:
            continue
        x0, y0, w, h = info[lab, :4]
        pad = 3
        xa, ya = max(x0 - pad, 0), max(y0 - pad, 0)
        xb, yb = min(x0 + w + pad, nx), min(y0 + h + pad, ny)
        comp = (labels[ya:yb, xa:xb] == lab).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        cnt = max(cs, key=cv2.contourArea)
        carea = comp.sum()
        stats["objects"] += 1
        shape = _snap_shape(cnt, carea)
        if shape is None:
            stats["left_alone"] += 1
            continue
        kind, poly = shape
        mask = np.zeros_like(comp)
        cv2.fillPoly(mask, [np.round(poly * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        inter, union = (mask & comp).sum(), (mask | comp).sum()
        if union == 0 or inter / union < min_iou:
            stats["left_alone"] += 1
            continue
        m = mask.astype(bool)
        sl = (slice(ya, yb), slice(xa, xb))
        core = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool) & valid[sl]
        if core.sum() < 10:
            stats["left_alone"] += 1
            continue
        coef, rms = _fit_plane(xx[sl][core].astype(float), yy[sl][core].astype(float), zsm[sl][core])
        plane = coef[0] * xx[sl] + coef[1] * yy[sl] + coef[2]
        # the ground that the outline cuts off: back to terrain
        cut = comp.astype(bool) & ~m
        zs = new_z[sl]
        rs = new_rgb[sl]
        zs[cut] = dtm[sl][cut]
        if rms <= max_plane_rms:
            zs[m] = plane[m]
            stats["flat_tops"] += 1
        if (m & ~valid[sl]).any() or (m & ~comp.astype(bool)).any():
            extra = m & ~comp.astype(bool)
            rs[extra] = np.median(rgb[sl][comp.astype(bool)], axis=0).astype(np.uint8)
            if rms > max_plane_rms:
                zs[extra] = dtm[sl][extra] + np.median(ndsm[sl][comp.astype(bool)])
        stats[{"rectangle": "rectangles", "circle": "circles", "polygon": "polygons"}[kind]] += 1
    # green things stay organic, but lose the single cell spikes
    if veg.any():
        med = cv2.medianBlur(_fill_nan(new_z).astype(np.float32), 5)
        new_z = np.where(veg & ~np.isnan(new_z), med, new_z)
    field["z"], field["rgb"] = new_z.astype(np.float32), new_rgb
    return stats
