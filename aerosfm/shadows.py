"""Cast shadows as a second ruler for height.

A shadow's length on the ground is a horizontal distance. In a near straight
down reconstruction, horizontal distances come from the GPS baselines and do not
change with a wrong focal length, while heights do. With the sun's elevation
known from the time and place,

    true height = shadow length * tan(sun elevation)

so the ratio of that to the reconstructed height measures the vertical scale
error. The height map only says where to look and how tall the roof seems; both
ends of each shadow (eave and tip) are found in the photos.

Grids are height maps with row 0 at the north edge, as written by products.py.
"""
import pathlib

import cv2
import numpy as np


def sun_position(unix_time, lat, lon):
    """(azimuth clockwise from north, elevation) in degrees. NOAA solar
    calculator formulas; no atmospheric refraction."""
    century = (unix_time / 86400.0 + 2440587.5 - 2451545.0) / 36525.0
    mean_long = np.radians((280.46646 + century * (36000.76983 + century * 0.0003032)) % 360)
    anomaly = np.radians(357.52911 + century * (35999.05029 - 0.0001537 * century))
    eccentricity = 0.016708634 - century * (0.000042037 + 0.0000001267 * century)
    center = (np.sin(anomaly) * (1.914602 - century * (0.004817 + 0.000014 * century))
              + np.sin(2 * anomaly) * (0.019993 - 0.000101 * century)
              + np.sin(3 * anomaly) * 0.000289)
    node = np.radians(125.04 - 1934.136 * century)
    ecliptic = mean_long + np.radians(center - 0.00569 - 0.00478 * np.sin(node))
    obliquity = np.radians(23 + (26 + (21.448 - century * (46.815 + century * (
        0.00059 - century * 0.001813))) / 60) / 60 + 0.00256 * np.cos(node))
    declination = np.arcsin(np.sin(obliquity) * np.sin(ecliptic))
    y = np.tan(obliquity / 2) ** 2
    equation_of_time = 4 * np.degrees(
        y * np.sin(2 * mean_long) - 2 * eccentricity * np.sin(anomaly)
        + 4 * eccentricity * y * np.sin(anomaly) * np.cos(2 * mean_long)
        - 0.5 * y * y * np.sin(4 * mean_long)
        - 1.25 * eccentricity ** 2 * np.sin(2 * anomaly))            # minutes
    solar_minutes = ((unix_time % 86400) / 60 + equation_of_time + 4 * lon) % 1440
    hour = np.radians(solar_minutes / 4 - 180)
    phi = np.radians(lat)
    elevation = np.arcsin(np.sin(phi) * np.sin(declination)
                          + np.cos(phi) * np.cos(declination) * np.cos(hour))
    azimuth = np.arctan2(np.sin(hour),
                         np.cos(hour) * np.sin(phi) - np.tan(declination) * np.cos(phi))
    return float((np.degrees(azimuth) + 180) % 360), float(np.degrees(elevation))


def _lookup(grid, west_north, cell, xy):
    """Nearest cell value at world positions xy (..., 2); NaN outside."""
    col = np.floor((xy[..., 0] - west_north[0]) / cell).astype(int)
    row = np.floor((west_north[1] - xy[..., 1]) / cell).astype(int)
    inside = (row >= 0) & (col >= 0) & (row < grid.shape[0]) & (col < grid.shape[1])
    out = np.full(xy.shape[:-1], np.nan, np.float32)
    out[inside] = grid[row[inside], col[inside]]
    return out


def _flat(values, limit):
    """Rows of values that are mostly present and vary less than limit."""
    present = np.isfinite(values).sum(axis=1) >= values.shape[1] - 1
    with np.errstate(invalid="ignore"):
        spread = np.full(len(values), np.inf)
        spread[present] = np.nanstd(values[present], axis=1)
    return spread < limit


def _straight_wall(smooth, rows, cols, away, window=9):
    """(coherence, facing) of the height step at each cell. coherence is near 1
    along a straight wall and low in tree crowns; facing is the cosine between
    the downhill direction and the direction away from the sun."""
    filled = np.where(np.isfinite(smooth), smooth, np.nanmedian(smooth)).astype(np.float32)
    gx = cv2.Sobel(filled, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(filled, cv2.CV_32F, 0, 1, ksize=3)
    size = (window, window)
    jxx, jyy, jxy = (cv2.boxFilter(a, -1, size)[rows, cols] for a in (gx * gx, gy * gy, gx * gy))
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-9)
    downhill = np.stack([-gx[rows, cols], gy[rows, cols]], 1)       # row 0 is north
    length = np.maximum(np.linalg.norm(downhill, axis=1), 1e-9)
    return coherence, (downhill @ away) / length


def casters(dsm, cell, west_north, azimuth, elevation, min_height=2.5, max_length=12.0,
            skip=None, min_coherence=0.7):
    """Roof edges that should throw a shadow onto flat ground.

    skip: boolean grid of cells (vegetation, say) that may be neither the roof
    nor the ground of a measurement.

    Returns a dict of arrays: xy (edge position), direction (unit, pointing away
    from the sun), predicted (shadow length in meters implied by the height map),
    ground (height at the shadow tip), height (roof above ground)."""
    away = -np.array([np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))])
    rise = np.tan(np.radians(elevation))
    smooth = cv2.medianBlur(np.asarray(dsm, np.float32), 3)
    smooth[~np.isfinite(dsm)] = np.nan
    rows, cols = np.nonzero(np.isfinite(smooth))
    xy = np.stack([west_north[0] + (cols + 0.5) * cell,
                   west_north[1] - (rows + 0.5) * cell], 1)

    def along(points, offsets):
        return _lookup(smooth, west_north, cell, points[:, None, :]
                       + np.asarray(offsets)[None, :, None] * away)

    # A drop of at least min_height within half a meter, going away from the sun.
    top = smooth[rows, cols]
    with np.errstate(invalid="ignore"):
        drop = top - along(xy, [1.5 * cell])[:, 0] > 0.7 * min_height
    coherence, facing = _straight_wall(smooth, rows, cols, away)
    drop &= (coherence >= min_coherence) & (facing >= 0.5)
    if skip is not None:
        drop &= ~skip[rows, cols]
    xy = xy[drop]
    roof_cells = along(xy, -cell * np.arange(1, 6))
    flat = _flat(roof_cells, 0.35)
    xy, roof = xy[flat], np.nanmedian(roof_cells[flat], axis=1)

    # March the sun ray away from the roof edge until it meets the height map.
    steps = np.arange(2 * cell, max_length + cell, cell / 2)
    surface = along(xy, steps)
    with np.errstate(invalid="ignore"):
        hit = surface >= roof[:, None] - steps[None, :] * rise
    found = hit.any(axis=1)
    first = np.argmax(hit, axis=1)
    xy, roof, first, surface = xy[found], roof[found], first[found], surface[found]

    # Lit ground just beyond the tip must be flat; its height sets the length.
    tip = steps[first]
    beyond = _lookup(smooth, west_north, cell, xy[:, None, :]
                     + (tip[:, None] + np.linspace(0.3, 1.5, 6))[:, :, None] * away)
    flat = _flat(beyond, 0.25)
    tip = tip[flat]
    xy, roof, beyond = xy[flat], roof[flat], beyond[flat]
    if skip is not None:
        clear = _lookup(skip.astype(np.float32), west_north, cell,
                        xy + (tip + 0.5)[:, None] * away) == 0
        xy, roof, beyond = xy[clear], roof[clear], beyond[clear]
    ground = np.nanmedian(beyond, axis=1)
    height = roof - ground
    keep = (height >= min_height) & (height / rise <= max_length - 1)
    return {"xy": xy[keep], "direction": np.tile(away, (keep.sum(), 1)),
            "predicted": height[keep] / rise, "ground": ground[keep], "height": height[keep]}


def _first_rise(values, level, hold):
    """Fractional index of the first sustained crossing above level, or None."""
    above = values > level
    for k in range(1, len(values) - hold):
        if above[k] and not above[k - 1] and above[k:k + hold].all():
            return k - 1 + (level - values[k - 1]) / (values[k] - values[k - 1])
    return None


def shadow_length(profile, step, start, min_contrast=1.8):
    """Distance at which a brightness profile leaves shadow, or None.

    profile samples brightness at start, start + step, ... going away from the
    roof edge. The search range is fixed, never centred on the expected length,
    so that noise cannot look like agreement with the height map. The edge is
    placed half way between the shadow and the ground just outside it, not some
    brighter surface further along."""
    profile = np.asarray(profile, np.float32)
    if not np.isfinite(profile).all():
        return None
    smooth = np.convolve(np.pad(profile, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    lead = max(int(round(0.6 / step)), 3)
    hold = max(int(round(0.4 / step)), 3)
    dark = float(np.median(smooth[:lead]))
    clear = max(min_contrast * dark, dark + 20.0)
    if np.median(smooth[:lead]) >= clear or smooth.max() < clear:
        return None
    first = _first_rise(smooth, clear, hold)          # plainly out of the shadow
    if first is None:
        return None                       # the edge does not start in clear shadow
    after = int(first) + max(int(round(0.2 / step)), 2)
    local = float(np.median(smooth[after:after + int(round(0.8 / step))]))
    if local < clear:
        return None
    edge = _first_rise(smooth, (dark + local) / 2, hold)
    return None if edge is None else float(start + edge * step)


def roof_edge(profile, step, start, min_contrast=1.8):
    """Distance at which a brightness profile drops from a lit roof into shadow,
    or None. Taken from the photo, so that the height map's idea of where the
    wall stands (often half a meter out) does not enter the length."""
    profile = np.asarray(profile, np.float32)
    if not np.isfinite(profile).all():
        return None
    side = max(int(round(0.3 / step)), 3)
    if len(profile) < 2 * side + 1:
        return None
    mean = np.convolve(profile, np.ones(side) / side, mode="valid")
    before, after = mean[:-side], mean[side:]          # windows either side of k
    k = int(np.argmax(before - after))
    if before[k] < min_contrast * max(after[k], 1.0):
        return None
    level = (before[k] + after[k]) / 2
    window = profile[k:k + 2 * side]
    under = np.flatnonzero((window[1:] < level) & (window[:-1] >= level))
    if not len(under):
        return None
    j = k + under[np.argmin(np.abs(under + 1 - side))]    # crossing nearest the step
    fraction = (profile[j] - level) / (profile[j] - profile[j + 1])
    return float(start + (j + fraction) * step)


def measure(edges, sample, step=0.05, back=2.0, reach=10.0):
    """Shadow length in meters for every caster, from roof edge to shadow tip
    as seen in the photos (NaN where either end is unreadable).

    sample(points (n, 3), edge_xy, direction) returns brightness at n world
    points, NaN where it cannot see them."""
    length = np.full(len(edges["xy"]), np.nan)
    on_roof = np.arange(-back, 0.8, step)
    on_ground = np.arange(0.1, reach, step)
    for i, (xy, away, ground, height) in enumerate(zip(
            edges["xy"], edges["direction"], edges["ground"], edges["height"])):
        def read(distance, z):
            points = np.empty((len(distance), 3))
            points[:, :2] = xy + distance[:, None] * away
            points[:, 2] = z
            return sample(points, xy, away)

        # Each end is read at its own height, or relief would shift it.
        eave = roof_edge(read(on_roof, ground + height), step, on_roof[0])
        if eave is None:
            continue
        tip = shadow_length(read(on_ground, ground), step, on_ground[0])
        if tip is not None and tip - eave > 0.3:
            length[i] = tip - eave
    return length


def fit_scale(length, height, elevation, xy, tile=15.0, resamples=500, seed=0):
    """True height over reconstructed height: the median over edges of
    length * tan(elevation) / height.

    stderr comes from resampling whole tiles of ground, because neighbouring
    edge cells are not independent. Returns None with too little to measure."""
    good = np.isfinite(length)
    if good.sum() < 20:
        return None
    ratio = length[good] * np.tan(np.radians(elevation)) / height[good]
    tiles = np.unique(np.floor(xy[good] / tile).astype(int), axis=0,
                      return_inverse=True)[1].ravel()
    members = [np.flatnonzero(tiles == t) for t in range(tiles.max() + 1)]
    rng = np.random.default_rng(seed)
    medians = [np.median(ratio[np.concatenate(
        [members[t] for t in rng.integers(0, len(members), len(members))])])
        for _ in range(resamples)]
    return {"scale": float(np.median(ratio)), "stderr": float(np.std(medians)),
            "edges": int(good.sum()), "tiles": len(members),
            "spread": float(1.4826 * np.median(np.abs(ratio - np.median(ratio))))}


class ImageSampler:
    """Brightness of ground points, read from the original photos at full
    resolution. Uses the closest camera on the far side of the wall from the sun,
    which can see the foot of the wall."""

    def __init__(self, rec, image_dir):
        self.rec, self.image_dir = rec, pathlib.Path(image_dir)
        self.ids = list(rec.reg_image_ids())
        self.centers = np.array([rec.image(i).projection_center() for i in self.ids])
        self.cache = {}

    def _gray(self, name):
        if name not in self.cache:
            image = cv2.imread(str(self.image_dir / name), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(self.image_dir / name)
            self.cache[name] = image
        return self.cache[name]

    def __call__(self, points, edge_xy, away):
        offset = self.centers[:, :2] - edge_xy
        order = np.argsort(np.linalg.norm(offset, axis=1))
        for k in order:
            if offset[k] @ away <= 0:
                continue
            im = self.rec.image(self.ids[k])
            pose = im.cam_from_world().matrix()
            local = points @ pose[:, :3].T + pose[:, 3]
            if (local[:, 2] <= 1).any():
                continue
            camera = self.rec.camera(im.camera_id)
            pixels = np.asarray(camera.img_from_cam(local), np.float32) - 0.5
            margin = 2
            if not ((pixels >= margin).all() and (pixels[:, 0] < camera.width - margin).all()
                    and (pixels[:, 1] < camera.height - margin).all()):
                continue
            values = cv2.remap(self._gray(im.name), pixels[:, 0].reshape(1, -1),
                               pixels[:, 1].reshape(1, -1), cv2.INTER_LINEAR)
            return values.ravel().astype(np.float32)
        return np.full(len(points), np.nan, np.float32)
