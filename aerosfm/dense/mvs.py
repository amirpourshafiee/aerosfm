"""Per image depth maps and their fusion into one point cloud."""
import ctypes
import pathlib

import cv2
import numpy as np
import pycolmap

from ..cbuild import load

_SOURCE = pathlib.Path(__file__).with_name("patchmatch.c")


def _load():
    """Compile the C core on first use."""
    return load(_SOURCE)


def patchmatch(ref, sources, K_ref, K_src, rel_poses, zmin, zmax, init=None,
               iterations=4, seed=1):
    """ref, sources: gray float32 in [0, 1], same size. rel_poses: (R, t) taking
    reference camera coordinates into each source camera.
    Returns depth, normal, cost."""
    h, w = ref.shape
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    ref = f32(ref)
    src = f32(np.stack(sources))
    Kinv = np.linalg.inv(K_ref)
    A = f32(np.stack([K @ R @ Kinv for K, (R, _) in zip(K_src, rel_poses)]))
    b = f32(np.stack([K @ t for K, (_, t) in zip(K_src, rel_poses)]))
    # Array index (u, v) is pixel center (u + 0.5, v + 0.5).
    shift = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    A = f32(np.stack([np.linalg.inv(shift) @ a @ shift for a in A]))
    b = f32(b @ np.linalg.inv(shift).T)
    intr = f32([K_ref[0, 0], K_ref[1, 1], K_ref[0, 2] - 0.5, K_ref[1, 2] - 0.5])
    depth = np.zeros((h, w), np.float32)
    normal = np.zeros((h, w, 3), np.float32)
    cost = np.zeros((h, w), np.float32)
    init = None if init is None else f32(init)
    ptr = lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p)
    fn = _load().patchmatch
    fn.restype = None
    fn(ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(len(sources)), ptr(ref), ptr(src),
       ptr(A), ptr(b), ptr(intr), ctypes.c_float(zmin), ctypes.c_float(zmax), ptr(init),
       ctypes.c_int(iterations), ctypes.c_uint(seed), ptr(depth), ptr(normal), ptr(cost))
    return depth, normal, cost


def load_views(rec, image_dir, max_size=800):
    """Undistorted pinhole views of every registered image at dense resolution."""
    views = {}
    for image_id in rec.reg_image_ids():
        im = rec.image(image_id)
        cam = rec.camera(im.camera_id)
        bgr = cv2.imread(str(pathlib.Path(image_dir) / im.name), cv2.IMREAD_COLOR)
        scale = min(1.0, max_size / max(bgr.shape[:2]))
        w, h = round(bgr.shape[1] * scale), round(bgr.shape[0] * scale)
        K = np.array(cam.calibration_matrix(), float)
        K[0] *= w / cam.width
        K[1] *= h / cam.height
        # Target pinhole pixel -> ray -> distorted source pixel.
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]], -1).reshape(-1, 2)
        full = np.asarray(cam.img_from_cam(np.c_[rays, np.ones(len(rays))]), np.float32)
        mx = (full[:, 0] - 0.5).reshape(h, w).astype(np.float32)
        my = (full[:, 1] - 0.5).reshape(h, w).astype(np.float32)
        small = cv2.remap(bgr, mx, my, cv2.INTER_AREA if scale == 1 else cv2.INTER_LINEAR)
        cfw = im.cam_from_world()
        views[image_id] = {
            "name": im.name, "K": K, "R": cfw.rotation.matrix(), "t": np.array(cfw.translation),
            "bgr": small, "gray": cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255,
        }
    return views


def sparse_observations(rec):
    """image_id -> (point ids, xyz)."""
    out = {}
    for image_id in rec.reg_image_ids():
        ids = [p.point3D_id for p in rec.image(image_id).points2D if p.has_point3D()]
        xyz = np.array([rec.point3D(i).xyz for i in ids]).reshape(-1, 3)
        out[image_id] = (np.array(ids, np.int64), xyz)
    return out


def select_sources(rec, views, observations, image_id, count=4, best_angle=10.0):
    """Rank neighbors by shared points, favoring useful triangulation angles."""
    center = lambda i: -views[i]["R"].T @ views[i]["t"]
    mine, xyz = observations[image_id]
    scored = []
    for other in views:
        if other == image_id:
            continue
        _, at, _ = np.intersect1d(mine, observations[other][0], return_indices=True)
        if len(at) < 20:
            continue
        a, b = xyz[at] - center(image_id), xyz[at] - center(other)
        cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        sigma = np.where(ang <= best_angle, 4.0, 15.0)
        scored.append((float(np.exp(-0.5 * ((ang - best_angle) / sigma) ** 2).sum()), other))
    return [i for _, i in sorted(scored, reverse=True)[:count]]


def depth_range(view, xyz, margin=0.15):
    z = xyz @ view["R"][2] + view["t"][2]
    z = z[z > 0]
    lo, hi = np.percentile(z, [1, 99])
    pad = margin * (hi - lo) + 0.02 * hi
    return max(lo - pad, 0.05 * lo), hi + pad


def depth_maps(rec, image_dir, max_size=800, sources=4, iterations=4, prior=None,
               image_ids=None, log=lambda *_: None):
    """Returns (views, maps) with maps[image_id] = dict(depth, cost, sources)."""
    views = load_views(rec, image_dir, max_size)
    obs = sparse_observations(rec)
    wanted = list(image_ids) if image_ids is not None else sorted(views)
    maps = {}
    for n, i in enumerate(wanted):
        v = views[i]
        src = select_sources(rec, views, obs, i, sources)
        if not src or len(obs[i][1]) < 30:
            continue
        zmin, zmax = depth_range(v, obs[i][1])
        rel = []
        for j in src:
            R = views[j]["R"] @ v["R"].T
            rel.append((R, views[j]["t"] - R @ v["t"]))
        init = prior(v, obs[i][1], zmin, zmax) if prior else None
        depth, _, cost = patchmatch(v["gray"], [views[j]["gray"] for j in src], v["K"],
                                    [views[j]["K"] for j in src], rel, zmin, zmax, init,
                                    iterations, seed=i + 1)
        depth[cost > 0.6] = 0
        maps[i] = {"depth": depth, "cost": cost, "sources": src}
        log(f"[dense] {n + 1}/{len(wanted)} {v['name']}")
    return views, maps


def _backproject(view, u, v, z):
    K = view["K"]
    cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    return (cam - view["t"]) @ view["R"]


def fuse(views, maps, min_consistent=2, max_reproj=1.5, max_rel_depth=0.01):
    """Keep a pixel only if at least min_consistent other depth maps agree with
    it. Returns (points (N, 3), colors (N, 3) RGB, per image accepted masks)."""
    used = {i: np.zeros(m["depth"].shape, bool) for i, m in maps.items()}
    accepted, points, colors = {}, [], []
    for i, m in maps.items():
        view, depth = views[i], m["depth"]
        v0, u0 = np.nonzero(depth > 0)
        if not len(u0):
            continue
        X = _backproject(view, u0, v0, depth[v0, u0])
        total, count = X.copy(), np.zeros(len(u0), int)
        matched = []
        for j in m["sources"]:
            if j not in maps:
                continue
            other, od = views[j], maps[j]["depth"]
            h, w = od.shape
            cam = X @ other["R"].T + other["t"]
            z = cam[:, 2]
            front = z > 1e-6
            zs = np.where(front, z, 1.0)
            u = np.floor(other["K"][0, 0] * cam[:, 0] / zs + other["K"][0, 2]).astype(int)
            v = np.floor(other["K"][1, 1] * cam[:, 1] / zs + other["K"][1, 2]).astype(int)
            inside = front & (u >= 0) & (v >= 0) & (u < w) & (v < h)
            k = np.flatnonzero(inside)
            d = od[v[k], u[k]]
            k, d = k[d > 0], d[d > 0]
            Y = _backproject(other, u[k], v[k], d)
            back = Y @ view["R"].T + view["t"]
            zb = back[:, 2]
            ub = view["K"][0, 0] * back[:, 0] / zb + view["K"][0, 2] - 0.5
            vb = view["K"][1, 1] * back[:, 1] / zb + view["K"][1, 2] - 0.5
            good = ((np.hypot(ub - u0[k], vb - v0[k]) < max_reproj)
                    & (np.abs(zb - depth[v0[k], u0[k]]) < max_rel_depth * depth[v0[k], u0[k]]))
            k = k[good]
            count[k] += 1
            total[k] += Y[good]
            matched.append((j, k, u[k], v[k]))
        keep = count >= min(min_consistent, max(len(m["sources"]), 1))
        mask = np.zeros(depth.shape, bool)
        mask[v0[keep], u0[keep]] = True
        accepted[i] = mask
        emit = keep & ~used[i][v0, u0]
        points.append(total[emit] / (count[emit, None] + 1))
        colors.append(view["bgr"][v0[emit], u0[emit], ::-1])
        for j, k, u, v in matched:
            sel = keep[k]
            used[j][v[sel], u[sel]] = True
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), accepted
    return np.concatenate(points), np.concatenate(colors), accepted
