"""Monocular depth prior from a foundation model (Depth Anything V2 Small,
Apache 2.0 license).

The network only proposes depth hypotheses. PatchMatch still has to verify each
one photometrically and across views, so a hallucinated surface cannot enter
the output on the network's word alone.
"""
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


class DepthPrior:
    def __init__(self, model=MODEL):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModelForDepthEstimation.from_pretrained(model).eval()

    def inverse_depth(self, bgr):
        """Relative inverse depth, resized to the input."""
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        with self.torch.inference_mode():
            out = self.model(**self.processor(images=rgb, return_tensors="pt")).predicted_depth
            out = self.torch.nn.functional.interpolate(
                out[None], size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return out[0, 0].numpy()

    def __call__(self, view, xyz, zmin, zmax):
        """Metric depth proposal for a view, scaled with its sparse points."""
        rel = self.inverse_depth(view["bgr"])
        cam = xyz @ view["R"].T + view["t"]
        K = view["K"]
        z = cam[:, 2]
        front = z > 0
        u = np.floor(K[0, 0] * cam[front, 0] / z[front] + K[0, 2]).astype(int)
        v = np.floor(K[1, 1] * cam[front, 1] / z[front] + K[1, 2]).astype(int)
        inside = (u >= 0) & (v >= 0) & (u < rel.shape[1]) & (v < rel.shape[0])
        if inside.sum() < 30:
            return None
        a, b = fit_inverse_depth(rel[v[inside], u[inside]], z[front][inside])
        inv = np.clip(a * rel + b, 1.0 / zmax, 1.0 / zmin)
        return (1.0 / inv).astype(np.float32)
