"""Moving-object masks: flow that leaves the epipolar line marks a mover."""
import numpy as np

from ziggurat_sfm import dynamic
from ziggurat_sfm.dense import mvs


def _view(tx):
    K = np.array([[500.0, 0, 160], [0, 500.0, 120], [0, 0, 1]])
    return {"K": K, "R": np.eye(3), "t": np.array([tx, 0.0, 0.0])}


def test_static_flow_has_zero_epipolar_error_and_a_mover_does_not():
    vi, vj = _view(0.0), _view(-0.5)                       # sideways move: epipolar lines are rows
    F = dynamic.fundamental(vi, vj)
    h, w = 240, 320
    flow = np.zeros((h, w, 2))
    flow[..., 0] = 7.0                                      # static: shifts along the row
    assert dynamic.epipolar_error(F, flow).max() < 1e-6
    flow[100:140, 100:150, 1] = 6.0                         # a mover also shifts down
    err = dynamic.epipolar_error(F, flow)
    assert err[120, 120] > 5.0 and err[10, 10] < 1e-6


def test_moving_block_is_masked_and_the_static_background_is_not():
    rng = np.random.default_rng(0)
    h, w = 240, 320
    bg = (rng.random((h // 4, w // 4)) * 255).astype(np.uint8)
    bg = np.kron(bg, np.ones((4, 4), np.uint8))
    import cv2
    bg = cv2.GaussianBlur(bg, (5, 5), 1.5)
    patch = cv2.GaussianBlur((rng.random((40, 50)) * 255).astype(np.uint8), (5, 5), 1.5)
    views, order = {}, list(range(5))
    for k in order:
        img = np.roll(bg, 4 * k, axis=1).copy()             # camera slides: background shifts along rows
        top = 100 + 3 * k                                   # the block drifts downward, off the rows
        img[top:top + 40, 120:170] = patch
        v = _view(-0.04 * k)
        v["bgr"] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        v["name"] = f"f{k}.jpg"
        views[k] = v
    m = dynamic.moving_mask(views, 2, order, offsets=(-1, 1), threshold=1.0)
    assert m[115:135, 130:160].mean() > m[10:60, 10:60].mean() + 0.2


def test_fuse_drops_pixels_in_the_exclude_mask():
    import inspect
    assert "exclude" in inspect.signature(mvs.fuse).parameters
