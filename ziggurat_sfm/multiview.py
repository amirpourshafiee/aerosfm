"""Follow each 3D point through every view that should see it.

Feature detectors only link a point across the images where they happened to
fire on it. Here the current cameras predict where each point appears in the
other images, the patch is warped to that viewpoint and aligned to a fraction of
a pixel. Tracks get longer, including across flight lines. With consensus, every
view is aligned to the average patch of the track instead of one noisy view.

Measured verdict (benchmarks/multiview_ablation.py, three real scenes): smaller
pixel error and longer tracks, but no better camera poses, and the averaged patch
added nothing. So the pipeline does not call this, and consensus is off."""
import ctypes
import pathlib

import cv2
import numpy as np
import pycolmap

from .cbuild import load
from .subpixel import local_affines

_SOURCE = pathlib.Path(__file__).with_name("subpixel.c")


def align_tracks(images, start, image_id, xy, affine, radius=10, max_shift=3.0,
                 consensus=False, min_score=0.8):
    """start: track boundaries (n_tracks + 1). Each track's first row is its
    reference view. Returns (shift per row, correlation per row; -1 failed)."""
    lib = load(_SOURCE)
    images = [np.ascontiguousarray(im, np.uint8) for im in images]
    pointers = (ctypes.c_void_p * len(images))(*[im.ctypes.data for im in images])
    widths = np.array([im.shape[1] for im in images], np.int32)
    heights = np.array([im.shape[0] for im in images], np.int32)
    start = np.ascontiguousarray(start, np.int32)
    image_id = np.ascontiguousarray(image_id, np.int32)
    xy = np.ascontiguousarray(xy, np.float64)
    affine = np.ascontiguousarray(affine, np.float64)
    shift = np.zeros((len(image_id), 2), np.float64)
    score = np.zeros(len(image_id), np.float32)
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    fn = lib.align_tracks
    fn.restype = None
    fn(pointers, ptr(widths), ptr(heights), ctypes.c_int(len(start) - 1), ptr(start),
       ptr(image_id), ptr(xy), ptr(affine), ctypes.c_int(radius), ctypes.c_double(max_shift),
       ctypes.c_int(bool(consensus)), ctypes.c_double(min_score), ptr(shift), ptr(score))
    return shift, score


def _visible(points, cam, R, t, margin):
    """(indices of points that project inside the image, their pixels)."""
    local = points @ R.T + t
    front = np.flatnonzero(local[:, 2] > 0)
    # Lens polynomials fold back far outside the field of view: cut there first.
    corners = np.array([[0, 0], [cam.width, 0], [0, cam.height], [cam.width, cam.height]], float)
    limit = 1.05 * np.abs(np.asarray(cam.cam_from_img(corners))).max(axis=0)
    ray = local[front, :2] / local[front, 2:]
    front = front[(np.abs(ray) <= limit).all(axis=1)]
    uv = np.asarray(cam.img_from_cam(local[front])).reshape(-1, 2)
    inside = ((uv >= margin) & (uv <= [cam.width - margin, cam.height - margin])).all(axis=1)
    return front[inside], uv[inside]


def extend_tracks(rec, image_dir, radius=10, max_track=12, min_score=0.8, min_new_score=0.85,
                  max_shift=3.0, max_reproj=3.0, consensus=False, seed=0):
    """Refine existing observations and add new ones. Edits rec in place.

    max_track limits the views per point (0 adds none). Returns counts."""
    ids = sorted(rec.reg_image_ids())
    index = {image_id: k for k, image_id in enumerate(ids)}
    grays, cams, rots, trans, xy_of = [], [], [], [], []
    for image_id in ids:
        im = rec.image(image_id)
        grays.append(cv2.imread(str(pathlib.Path(image_dir) / im.name), cv2.IMREAD_GRAYSCALE))
        cams.append(rec.camera(im.camera_id))
        pose = im.cam_from_world()
        rots.append(pose.rotation.matrix())
        trans.append(np.array(pose.translation))
        xy_of.append(np.array([p.xy for p in im.points2D]).reshape(-1, 2))

    point_ids = sorted(rec.point3D_ids())
    points = np.array([rec.point3D(p).xyz for p in point_ids])
    margin = 2 * radius + max_shift
    seen = [[] for _ in point_ids]                   # (image, projected pixel)
    for k in range(len(ids)):
        which, uv = _visible(points, cams[k], rots[k], trans[k], margin)
        for i, pixel in zip(which, uv):
            seen[i].append((k, pixel))

    rng = np.random.default_rng(seed)
    start, image, xy, predicted, keypoint, owner = [0], [], [], [], [], []
    for i, pid in enumerate(point_ids):
        track = [(index[e.image_id], e.point2D_idx)
                 for e in rec.point3D(pid).track.elements if e.image_id in index]
        if len(track) < 2:
            continue
        centre = [np.array([cams[k].width, cams[k].height]) / 2 for k, _ in track]
        anchor = int(np.argmin([np.sum((xy_of[k][j] - c) ** 2)
                                for (k, j), c in zip(track, centre)]))
        track.insert(0, track.pop(anchor))
        have = {k for k, _ in track}
        new = [(k, pixel) for k, pixel in seen[i] if k not in have]
        room = max(0, max_track - len(track))
        if len(new) > room:
            new = [new[j] for j in rng.choice(len(new), room, replace=False)]
        for k, j in track:
            image.append(k)
            xy.append(xy_of[k][j])
            predicted.append((np.nan, np.nan))
            keypoint.append(j)
            owner.append(i)
        for k, pixel in new:
            image.append(k)
            xy.append(pixel)
            predicted.append(pixel)
            keypoint.append(-1)
            owner.append(i)
        start.append(len(image))
    if len(start) == 1:
        return {"moved": 0, "added": 0, "tried_new": 0}

    start, image, keypoint, owner = map(np.array, (start, image, keypoint, owner))
    xy, predicted = np.array(xy), np.array(predicted)
    reference = np.repeat(start[:-1], np.diff(start))          # row of each track's anchor
    affine = local_affines(image[reference], image, xy[reference], points[owner], cams,
                           rots, trans)
    affine[start[:-1]] = np.eye(2)
    area = np.abs(np.linalg.det(np.nan_to_num(affine)))
    unusable = ~np.isfinite(affine).all(axis=(1, 2)) | (area < 0.25) | (area > 4.0)
    affine[unusable] = 0                                   # zero warp: flat, never matches
    shift, score = align_tracks(grays, start, image, xy, affine.reshape(-1, 4), radius,
                                max_shift, consensus, min_score)
    refined = xy + shift

    moved = added = 0
    for row in np.flatnonzero(~unusable):
        k, pid = image[row], point_ids[owner[row]]
        if keypoint[row] >= 0:
            if score[row] >= min_score and np.any(shift[row]):
                rec.image(ids[k]).points2D[int(keypoint[row])].xy = refined[row]
                moved += 1
        elif (score[row] >= min_new_score
              and np.linalg.norm(refined[row] - predicted[row]) <= max_reproj):
            im = rec.image(ids[k])
            j = len(im.points2D)
            im.points2D.append(pycolmap.Point2D(refined[row]))
            rec.add_observation(pid, pycolmap.TrackElement(ids[k], j))
            added += 1
    return {"moved": moved, "added": added, "tried_new": int((keypoint < 0).sum())}
