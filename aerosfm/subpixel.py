"""Move keypoints of a track onto the same surface spot to a fraction of a pixel.

Detectors locate each keypoint on its own, so two views of one point disagree
by about a pixel. Aligning image patches after a first reconstruction (the idea
of Pixel-Perfect SfM, here with plain intensities instead of learned features)
removes most of that before the final adjustment."""
import ctypes
import pathlib

import cv2
import numpy as np

from .cbuild import load

_SOURCE = pathlib.Path(__file__).with_name("subpixel.c")


def align_patches(images, ref_id, tgt_id, ref_xy, tgt_xy, affine, radius=10, max_shift=3.0):
    """images: list of gray uint8. Returns (shift of each target, correlation)."""
    lib = load(_SOURCE)
    n = len(ref_id)
    images = [np.ascontiguousarray(im, np.uint8) for im in images]
    pointers = (ctypes.c_void_p * len(images))(*[im.ctypes.data for im in images])
    widths = np.array([im.shape[1] for im in images], np.int32)
    heights = np.array([im.shape[0] for im in images], np.int32)
    i32 = lambda a: np.ascontiguousarray(a, np.int32)
    f64 = lambda a: np.ascontiguousarray(a, np.float64)
    ref_id, tgt_id = i32(ref_id), i32(tgt_id)
    ref_xy, tgt_xy, affine = f64(ref_xy), f64(tgt_xy), f64(affine)
    shift = np.zeros((n, 2), np.float64)
    score = np.zeros(n, np.float32)
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    fn = lib.align_patches
    fn.restype = None
    fn(pointers, ptr(widths), ptr(heights), ctypes.c_int(n), ptr(ref_id), ptr(tgt_id),
       ptr(ref_xy), ptr(tgt_xy), ptr(affine), ctypes.c_int(radius),
       ctypes.c_double(max_shift), ptr(shift), ptr(score))
    return shift, score


def refine_tracks(rec, image_dir, radius=10, min_score=0.8, max_shift=3.0):
    """Align every observation to the most central observation of its track.
    Edits rec in place. Returns (observations moved, observations tried)."""
    ids = sorted(rec.reg_image_ids())
    grays, cams, rots, trans, centres = [], [], [], [], []
    for image_id in ids:
        im = rec.image(image_id)
        gray = cv2.imread(str(pathlib.Path(image_dir) / im.name), cv2.IMREAD_GRAYSCALE)
        grays.append(gray)
        cams.append(rec.camera(im.camera_id))
        pose = im.cam_from_world()
        rots.append(pose.rotation.matrix())
        trans.append(np.array(pose.translation))
        centres.append(np.array([gray.shape[1], gray.shape[0]]) / 2)
    index = {image_id: k for k, image_id in enumerate(ids)}
    xy_of = [np.array([p.xy for p in rec.image(i).points2D]) for i in ids]

    ref_rows, tgt_rows, points = [], [], []          # rows of (image, keypoint)
    for point in rec.points3D.values():
        obs = [(index[e.image_id], e.point2D_idx) for e in point.track.elements
               if e.image_id in index]
        if len(obs) < 2:
            continue
        ref = min(obs, key=lambda o: float(np.sum((xy_of[o[0]][o[1]] - centres[o[0]]) ** 2)))
        for o in obs:
            if o[0] != ref[0]:
                ref_rows.append(ref)
                tgt_rows.append(o)
                points.append(point.xyz)
    if not ref_rows:
        return 0, 0
    ref_rows, tgt_rows = np.array(ref_rows), np.array(tgt_rows)
    points = np.array(points)
    ref_xy = np.array([xy_of[i][j] for i, j in ref_rows])
    tgt_xy = np.array([xy_of[i][j] for i, j in tgt_rows])

    affine = local_affines(ref_rows[:, 0], tgt_rows[:, 0], ref_xy, points, cams, rots, trans)
    area = np.abs(np.linalg.det(affine))
    usable = np.flatnonzero(np.isfinite(area) & (area > 0.25) & (area < 4.0))
    shift, score = align_patches(grays, ref_rows[usable, 0], tgt_rows[usable, 0],
                                 ref_xy[usable], tgt_xy[usable],
                                 affine[usable].reshape(-1, 4), radius, max_shift)
    good = score >= min_score
    for row, delta in zip(usable[good], shift[good]):
        k, j = tgt_rows[row]
        rec.image(ids[k]).points2D[int(j)].xy = tgt_xy[row] + delta
    return int(good.sum()), len(ref_rows)


def local_affines(ref, tgt, ref_xy, points, cams, rots, trans, step=8.0):
    """2x2 map from pixel offsets in the reference view to offsets in the target
    view, assuming the surface faces the reference camera at the point."""
    n = len(ref)
    out = np.full((n, 2, 2), np.nan)
    corners = ref_xy[:, None, :] + np.array([[0, 0], [step, 0], [0, step]])   # n, 3, 2
    rays = np.ones((n, 3, 3))
    depth = np.zeros(n)
    for k in np.unique(ref):
        sel = ref == k
        rays[sel, :, :2] = np.asarray(cams[k].cam_from_img(corners[sel].reshape(-1, 2))).reshape(
            -1, 3, 2)
        depth[sel] = points[sel] @ rots[k][2] + trans[k][2]
    in_ref = rays * depth[:, None, None]             # plane z = depth
    for k in np.unique(ref):
        sel = ref == k
        in_ref[sel] = (in_ref[sel] - trans[k]) @ rots[k]        # now world
    for k in np.unique(tgt):
        sel = tgt == k
        local = in_ref[sel] @ rots[k].T + trans[k]
        uv = np.asarray(cams[k].img_from_cam(local.reshape(-1, 3))).reshape(-1, 3, 2)
        uv[local[..., 2] <= 0] = np.nan
        out[sel] = np.stack([uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], axis=-1) / step
    return out
