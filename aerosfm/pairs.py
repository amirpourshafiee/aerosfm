"""Choose which image pairs to match.

Video order gives sequential pairs. GPS gives loop closures between flight
lines, and removes the look alike pairs that are physically impossible
(repeated rooftops far apart), which is a common source of broken models.
"""
import numpy as np
from scipy.spatial import cKDTree


def sequential_pairs(n, window=4):
    return {(i, j) for i in range(n) for j in range(i + 1, min(n, i + window + 1))}


def spatial_pairs(positions, k=8, exclude_window=4):
    """For each image, its k horizontally nearest images that are not already
    sequential neighbors. positions: (n, 3) ENU, NaN where unknown."""
    positions = np.asarray(positions, float)
    known = np.flatnonzero(np.isfinite(positions[:, :2]).all(axis=1))
    out = set()
    if len(known) < 2:
        return out
    tree = cKDTree(positions[known, :2])
    want = min(len(known), k + 2 * exclude_window + 1)
    for row, i in enumerate(known):
        _, nbr = tree.query(positions[i, :2], k=want)
        picked = 0
        for m in np.atleast_1d(nbr):
            j = int(known[m])
            if abs(j - int(i)) <= exclude_window:
                continue
            out.add((min(int(i), j), max(int(i), j)))
            picked += 1
            if picked >= k:
                break
    return out


def vlad_descriptors(descriptor_list, clusters=32, seed=0):
    """Global image descriptors (VLAD: Vector of Locally Aggregated
    Descriptors) from local ones, for retrieval when there is no GPS."""
    import cv2

    stack = np.concatenate([d[:500] for d in descriptor_list]).astype(np.float32)
    clusters = min(clusters, len(stack))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, _, centers = cv2.kmeans(stack, clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for d in descriptor_list:
        d = d.astype(np.float32)
        assign = ((d[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1) if len(d) < 4000 else \
            (-2 * d @ centers.T + (centers ** 2).sum(1)).argmin(1)
        v = np.zeros_like(centers)
        np.add.at(v, assign, d - centers[assign])
        # Power normalization. Per cluster normalization would inflate the noise
        # of near empty clusters to full weight.
        v = (np.sign(v) * np.sqrt(np.abs(v))).ravel()
        out.append(v / (np.linalg.norm(v) + 1e-12))
    return np.array(out)


def retrieval_pairs(global_desc, k=10):
    sim = global_desc @ global_desc.T
    np.fill_diagonal(sim, -np.inf)
    k = min(k, len(global_desc) - 1)
    return {(min(i, int(j)), max(i, int(j)))
            for i in range(len(global_desc)) for j in np.argsort(sim[i])[::-1][:k]}
