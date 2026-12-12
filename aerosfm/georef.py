"""Similarity transforms (rotation, translation, scale) between point sets."""
import numpy as np


def umeyama(src, dst, weights=None):
    """Least squares s, R, t with dst ~ s * R @ src + t (Umeyama 1991)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3:
        raise ValueError("need at least 3 point pairs")
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    xs, xd = src - ms, dst - md
    cov = (xd * w[:, None]).T @ xs
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var = float(w @ (xs ** 2).sum(axis=1))
    if var <= 0:
        raise ValueError("source points are coincident")
    s = float(np.trace(np.diag(D) @ S) / var)
    return s, R, md - s * R @ ms


def robust_sim3(src, dst, iterations=20, floor=0.5):
    """Iteratively reweighted (Cauchy) Umeyama, tolerant of GPS outliers."""
    w = np.ones(len(src))
    s, R, t = umeyama(src, dst)
    for _ in range(iterations):
        r = np.linalg.norm(dst - apply_sim3(s, R, t, src), axis=1)
        sigma = max(1.4826 * np.median(r), floor)
        w = 1.0 / (1.0 + (r / (2.0 * sigma)) ** 2)
        s, R, t = umeyama(src, dst, w)
    return s, R, t


def apply_sim3(s, R, t, pts):
    return s * np.asarray(pts, float) @ R.T + t
