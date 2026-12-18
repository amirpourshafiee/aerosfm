"""Masks for moving objects (cars, people), from the camera poses alone.

In a static scene a pixel in photo i can only move along its epipolar line in photo j, whose
position follows from the two poses. Dense optical flow gives where each pixel really went, so a
pixel whose flow ends far from its epipolar line belongs to something that moved. A car driving
along the camera's own direction of travel moves along the epipolar lines and is not caught; no
pose-only test can catch it."""
import cv2
import numpy as np


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fundamental(vi, vj):
    """F with x_j^T F x_i = 0 for a static point, from two views (R, t = cam_from_world, K)."""
    R = vj["R"] @ vi["R"].T
    t = vj["t"] - R @ vi["t"]
    return np.linalg.inv(vj["K"]).T @ _skew(t) @ R @ np.linalg.inv(vi["K"])


def epipolar_error(F, flow):
    """Pixel distance between where the flow sends each pixel and its epipolar line."""
    h, w = flow.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x = np.stack([u, v, np.ones_like(u)], -1)
    x2 = np.stack([u + flow[..., 0], v + flow[..., 1], np.ones_like(u)], -1)
    line = x @ F.T                                         # epipolar line in photo j, per pixel
    num = np.abs((x2 * line).sum(-1))
    return num / np.maximum(np.hypot(line[..., 0], line[..., 1]), 1e-12)


def moving_mask(views, i, order, offsets=(-2, -1, 1, 2), threshold=2.5, relative=0.2, min_gradient=6.0, grow=7):
    """Boolean mask (True = moves) for view i. order is the list of view ids in time order."""
    k = order.index(i)
    gray = {}

    def g(idx):
        if idx not in gray:
            gray[idx] = cv2.cvtColor(views[idx]["bgr"], cv2.COLOR_BGR2GRAY)
        return gray[idx]

    errs, mags = [], []
    for o in offsets:
        if not 0 <= k + o < len(order):
            continue
        j = order[k + o]
        flow = cv2.calcOpticalFlowFarneback(g(i), g(j), None, 0.5, 5, 31, 3, 7, 1.5, 0)
        mags.append(np.hypot(flow[..., 0], flow[..., 1]))
        errs.append(epipolar_error(fundamental(views[i], views[j]), flow))
    if len(errs) < 2:
        return np.zeros(g(i).shape, bool)
    err = np.median(np.stack(errs), axis=0)                # needs most neighbours to agree
    mag = np.median(np.stack(mags), axis=0)
    err = err - relative * mag                             # long flows are less accurate, allow more
    gx, gy = cv2.Sobel(g(i), cv2.CV_32F, 1, 0), cv2.Sobel(g(i), cv2.CV_32F, 0, 1)
    textured = np.hypot(gx, gy) > min_gradient             # flow is unreliable on flat areas
    m = ((err > threshold) & textured).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    return m.astype(bool)


def moving_masks(views, log=lambda *_: None, **kwargs):
    """{view id: mask} for every view, ordered by image name (video frames are named in time order)."""
    order = sorted(views, key=lambda i: views[i].get("name", i))
    masks = {}
    for n, i in enumerate(order):
        masks[i] = moving_mask(views, i, order, **kwargs)
        log(f"[moving] {n + 1}/{len(order)} {100 * masks[i].mean():.1f} percent moving")
    return masks
