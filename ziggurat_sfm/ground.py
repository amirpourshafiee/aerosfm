"""The dominant plane of a scene (usually the ground): find it, orient by it, snap points to it.

Depth from a forward-moving camera is noisy along the viewing direction, and each photo's depth
map carries its own small bias, so a flat road comes out as several sheets a few centimetres
apart. Snapping the points that lie near the dominant plane onto it puts them back on one plane."""
import numpy as np


def fit_plane(points, tolerance=None, iterations=300, sample=200_000, seed=0):
    """RANSAC plane through the largest flat part. Returns (normal, point on plane, inlier fraction),
    or (None, None, 0.0) with too few points. tolerance defaults to default_tolerance."""
    pts = np.asarray(points, np.float64)
    if len(pts) < 50:
        return None, None, 0.0
    rng = np.random.default_rng(seed)
    S = pts[rng.choice(len(pts), min(sample, len(pts)), replace=False)]
    if tolerance is None:
        tolerance = default_tolerance(S)
    best = (0, None, None)
    for _ in range(iterations):
        a, b, c = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        k = int((np.abs((S - a) @ n) < tolerance).sum())
        if k > best[0]:
            best = (k, n, a)
    k, n, a = best
    if n is None:
        return None, None, 0.0
    for _ in range(3):                                      # refit on the inliers (least squares)
        inl = S[np.abs((S - a) @ n) < tolerance]
        if len(inl) < 10:
            break
        a = inl.mean(axis=0)
        n = np.linalg.svd(inl - a, full_matrices=False)[2][2]
    return n, a, float((np.abs((S - a) @ n) < tolerance).mean())


def default_tolerance(points):
    """1 percent of the cloud's extent: the distance from the plane that counts as on it."""
    lo, hi = np.percentile(np.asarray(points, np.float64), [5, 95], axis=0)
    return 0.01 * float(np.linalg.norm(hi - lo))


def snap_to_plane(points, normal, origin, band):
    """Project the points that lie within band of the plane onto it.
    Returns (new points, number moved)."""
    pts = np.asarray(points, np.float64)
    d = (pts - origin) @ normal
    move = np.abs(d) < band
    out = pts.copy()
    out[move] -= d[move, None] * normal
    return out, int(move.sum())


def snap_along_rays(points, origins, normal, origin, band):
    """Like snap_to_plane, but a point moves along its own viewing ray (from the camera centre that
    produced it) to where the ray meets the plane. Depth is the noisy quantity in stereo and the
    ray direction is accurate, so this removes the streaks that point away from the camera, which
    a projection along the plane's normal leaves in place. Points whose ray is nearly parallel to
    the plane, or that would move by more than 3 times the band, fall back to the projection.
    Returns (new points, number moved)."""
    pts = np.asarray(points, np.float64)
    C = np.asarray(origins, np.float64)
    d = (pts - origin) @ normal
    move = np.abs(d) < band
    ray = pts - C
    denom = ray @ normal
    num = (origin - C) @ normal
    ok = move & (np.abs(denom) > 0.05 * np.linalg.norm(ray, axis=1))
    t = np.where(ok, num / np.where(ok, denom, 1.0), 1.0)
    ray_pts = C + t[:, None] * ray
    near = np.linalg.norm(ray_pts - pts, axis=1) <= 3.0 * band
    use_ray = ok & (t > 0) & near
    out = pts.copy()
    out[use_ray] = ray_pts[use_ray]
    rest = move & ~use_ray
    out[rest] -= d[rest, None] * normal
    return out, int(move.sum())


MIN_PLANE_FRACTION, MAX_PLANE_FRACTION = 0.2, 0.95


def snap_verdict(fraction):
    """(ok, reason): is snapping to this plane safe? The share of points within the tolerance of
    the plane must be large enough for it to be the ground, and not so large that the scene has
    no structure left at this tolerance. At 99.98 percent, snapping flattened the rooftops of a
    city clip whose relief was lost to a wrong lens: it cannot tell ground from roofs there."""
    if fraction < MIN_PLANE_FRACTION:
        return False, f"only {100 * fraction:.0f}% of the points lie on one plane, so there is no dominant ground"
    if fraction > MAX_PLANE_FRACTION:
        return False, (f"{100 * fraction:.2f}% of the points lie on one plane, so the scene has no relief "
                       "at this tolerance and snapping would flatten real structure (check the lens)")
    return True, ""
