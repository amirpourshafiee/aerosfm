"""Monocular depth prior from a foundation model (Depth Anything V2 Small,
Apache 2.0 license).

The network only proposes depth hypotheses. PatchMatch still has to verify each
one photometrically and across views, so a hallucinated surface cannot enter
the output on the network's word alone.

Two options follow recent PatchMatch work that starts from monocular depth
(DVP-MVS, SED-MVS): tiles fits the network's scale and offset per image region
from the sparse points instead of once per image, because a single fit cannot
undo the network's depth distortion across a wide aerial view; normals also
proposes a surface orientation from the prior's own shape, so PatchMatch starts
from a full plane rather than a depth with a random tilt.
"""
import pathlib

import cv2
import numpy as np

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def fit_inverse_depth(pred, z, iterations=10):
    """Fit 1/z = a * pred + b robustly (iteratively reweighted L1)."""
    A = np.stack([pred, np.ones_like(pred)], 1)
    y = 1.0 / z
    w = np.ones_like(y)
    for _ in range(iterations):
        coef = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        r = np.abs(A @ coef - y)
        w = 1.0 / np.sqrt(np.maximum(r, 0.5 * np.median(r) + 1e-12))
    return coef


def _fit_error(coef, pred, z):
    return float(np.median(np.abs(1.0 / np.maximum(coef[0] * pred + coef[1], 1e-9) - z) / z))


def fit_tiled(rel, u, v, z, tiles=4, min_points=25):
    """Inverse depth map from relative prediction rel, fitted to sparse depths z
    at pixels (u, v). One robust fit per tile (each tile window overlaps its
    neighbours by half a tile), blended smoothly between tile centres. A tile
    keeps the whole image fit unless it has min_points and its own fit is
    better on its points. tiles=1 is the plain single fit."""
    coef = fit_inverse_depth(rel[v, u], z)
    h, w = rel.shape
    if tiles <= 1:
        return coef[0] * rel + coef[1]
    grid = np.empty((tiles, tiles, 2), np.float32)
    th, tw = h / tiles, w / tiles
    for r in range(tiles):
        for c in range(tiles):
            inside = ((u >= (c - 0.5) * tw) & (u < (c + 1.5) * tw) &
                      (v >= (r - 0.5) * th) & (v < (r + 1.5) * th))
            grid[r, c] = coef
            if inside.sum() >= min_points:
                pred, zz = rel[v[inside], u[inside]], z[inside]
                local = fit_inverse_depth(pred, zz)
                if _fit_error(local, pred, zz) < _fit_error(coef, pred, zz):
                    grid[r, c] = local
    a = cv2.resize(np.ascontiguousarray(grid[..., 0]), (w, h), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(np.ascontiguousarray(grid[..., 1]), (w, h), interpolation=cv2.INTER_LINEAR)
    return a * rel + b


def normals_from_depth(depth, K):
    """Camera frame unit normals of a depth map, facing the camera (z < 0),
    the convention patchmatch uses. Pixels without depth get (0, 0, -1)."""
    h, w = depth.shape
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    P = np.stack([(uu - K[0, 2]) / K[0, 0] * depth, (vv - K[1, 2]) / K[1, 1] * depth, depth], -1)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    flip = np.sum(n * P, axis=-1) > 0                 # must face back along the ray
    n[flip] *= -1
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = (length[..., 0] > 1e-12) & (depth > 0)
    n = np.where(ok[..., None], n / np.maximum(length, 1e-12), np.array([0, 0, -1.0]))
    return n.astype(np.float32)


class DepthPrior:
    def __init__(self, model=MODEL, tiles=1, normals=False, cache_dir=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModelForDepthEstimation.from_pretrained(model).eval()
        self.tiles, self.normals = tiles, normals
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else None

    def inverse_depth(self, bgr, key=None):
        """Relative inverse depth, resized to the input. With a cache_dir and a
        key, each image goes through the network once."""
        path = None
        if self.cache_dir is not None and key is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"{key}_{bgr.shape[1]}x{bgr.shape[0]}.npy"
            if path.exists():
                return np.load(path)
        out = self._infer(bgr)
        if path is not None:
            np.save(path, out)
        return out

    def _infer(self, bgr):
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        with self.torch.inference_mode():
            out = self.model(**self.processor(images=rgb, return_tensors="pt")).predicted_depth
            out = self.torch.nn.functional.interpolate(
                out[None], size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return out[0, 0].numpy()

    def __call__(self, view, xyz, zmin, zmax):
        """Metric depth proposal for a view, scaled with its sparse points.
        Returns depth, or (depth, normal) when normals is on."""
        rel = self.inverse_depth(view["bgr"], pathlib.PurePath(view.get("name", "")).stem or None)
        cam = xyz @ view["R"].T + view["t"]
        K = view["K"]
        z = cam[:, 2]
        front = z > 0
        u = np.floor(K[0, 0] * cam[front, 0] / z[front] + K[0, 2]).astype(int)
        v = np.floor(K[1, 1] * cam[front, 1] / z[front] + K[1, 2]).astype(int)
        inside = (u >= 0) & (v >= 0) & (u < rel.shape[1]) & (v < rel.shape[0])
        if inside.sum() < 30:
            return None
        inv = fit_tiled(rel, u[inside], v[inside], z[front][inside], self.tiles)
        depth = (1.0 / np.clip(inv, 1.0 / zmax, 1.0 / zmin)).astype(np.float32)
        if self.normals:
            return depth, normals_from_depth(depth, K)
        return depth
