import copy

import cv2
import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import mapping, multiview, synthetic


def _noisy_views(count=8, noise=14.0, seed=3):
    """One textured surface seen `count` times with shifts and heavy sensor noise.
    Returns images, observation pixels and the true shift of every view."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(synthetic._texture(rng, 512), (0, 0), 1.0).astype(np.float32)
    shifts = np.r_[[[0.0, 0.0]], rng.uniform(-6, 6, (count - 1, 2))]
    images = []
    for s in shifts:
        warped = cv2.warpAffine(base, np.float32([[1, 0, s[0]], [0, 1, s[1]]]), (512, 512),
                                flags=cv2.INTER_CUBIC)
        images.append(np.clip(warped + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8))
    return images, shifts


def _spread(consensus, noise):
    """How far the views of a track disagree, after mapping back to one frame."""
    images, shifts = _noisy_views(noise=noise)
    rng = np.random.default_rng(4)
    points = rng.uniform(120, 390, (150, 2))
    views = len(images)
    start = np.arange(0, len(points) * views + 1, views)
    image_id = np.tile(np.arange(views), len(points))
    truth = (points[:, None, :] + shifts[None]).reshape(-1, 2)
    xy = truth + rng.normal(0, 0.7, truth.shape)         # about 0.74 px apart
    xy[start[:-1]] = points                              # the reference row
    shift, score = multiview.align_tracks(
        images, start, image_id, xy, np.tile([1.0, 0, 0, 1], (len(xy), 1)),
        consensus=consensus, min_score=0.5)
    back = (xy + shift).reshape(len(points), views, 2) - shifts[None]
    ok = score.reshape(len(points), views) >= 0.5
    spread = [np.linalg.norm(b[m] - np.median(b[m], axis=0), axis=1).mean()
              for b, m in zip(back, ok) if m.sum() >= views - 1]
    assert len(spread) > 100
    return float(np.median(spread))


@pytest.mark.parametrize("consensus", [False, True])
def test_views_of_a_track_agree_to_a_fraction_of_a_pixel(consensus):
    assert _spread(consensus, noise=0.0) < 0.06
    assert _spread(consensus, noise=4.0) < 0.2


def test_consensus_patch_is_no_worse_under_heavy_noise():
    # Measured: the gain over a single reference is negligible (under 3 percent).
    assert _spread(True, noise=8.0) <= _spread(False, noise=8.0) * 1.02


def _true_pixels(scene, rec, pid):
    """For a track, where its reference view's surface spot truly projects."""
    K = scene["K"]
    width, height = scene["size"]
    elements = rec.point3D(pid).track.elements
    first = min(elements, key=lambda e: float(np.sum(
        (rec.image(e.image_id).points2D[e.point2D_idx].xy - [width / 2, height / 2]) ** 2)))
    name = rec.image(first.image_id).name
    u, v = rec.image(first.image_id).points2D[first.point2D_idx].xy
    R, C = scene["poses"][name]
    z = scene["depths"][name][int(v), int(u)]
    world = C + z * (R.T @ np.linalg.solve(K, [u, v, 1.0]))
    out = {}
    for e in elements:
        R2, C2 = scene["poses"][rec.image(e.image_id).name]
        p = K @ (R2 @ (world - C2))
        out[e.image_id] = p[:2] / p[2]
    return out


def test_extension_adds_accurate_observations(scene, reconstruction):
    rec = copy.deepcopy(reconstruction[0])
    before = {pid: {e.image_id for e in p.track.elements} for pid, p in rec.points3D.items()}
    stats = multiview.extend_tracks(rec, scene["dir"])
    assert stats["added"] > 0.1 * len(before)
    errors = []
    for pid, old in list(before.items())[::7]:
        truth = None
        for e in rec.point3D(pid).track.elements:
            if e.image_id in old:
                continue
            truth = truth or _true_pixels(scene, rec, pid)
            errors.append(np.linalg.norm(
                rec.image(e.image_id).points2D[e.point2D_idx].xy - truth[e.image_id]))
    assert len(errors) > 50
    assert np.median(errors) < 0.6


def test_no_room_means_nothing_is_added(scene, reconstruction):
    rec = copy.deepcopy(reconstruction[0])
    n = rec.compute_num_observations()
    stats = multiview.extend_tracks(rec, scene["dir"], max_track=0)
    assert stats["added"] == 0
    assert rec.compute_num_observations() == n


@pytest.mark.parametrize("free", [True, False])
def test_camera_can_be_held_fixed(reconstruction, free):
    """With every camera group off, adjustment leaves the camera untouched."""
    rec = copy.deepcopy(reconstruction[0])      # the fixture is shared
    camera = next(iter(rec.cameras.values()))
    start = np.array(camera.params)
    start[0] *= 1.01                      # a wrong focal length to pull on
    camera.params = start
    mapping.bundle_adjust(rec, refine_focal_length=free, refine_extra_params=free,
                          refine_principal_point=False)
    moved = not np.allclose(next(iter(rec.cameras.values())).params, start)
    assert moved == free
