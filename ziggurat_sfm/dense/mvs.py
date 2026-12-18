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
               iterations=4, seed=1, init_normal=None, source_depths=None,
               geo_weight=0.2):
    """ref, sources: gray float32 in [0, 1], same size. rel_poses: (R, t) taking
    reference camera coordinates into each source camera.

    source_depths: one depth map per source (0 = unknown) switches on the cross
    view geometry check, weighted by geo_weight per pixel of disagreement.
    init and init_normal together resume from an earlier result.
    Returns depth, normal, cost (the image matching part alone)."""
    h, w = ref.shape
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    ref = f32(ref)
    src = f32(np.stack(sources))
    Kinv = np.linalg.inv(K_ref)
    # Array index (u, v) is pixel center (u + 0.5, v + 0.5).
    shift = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    unshift = np.linalg.inv(shift)
    A = f32(np.stack([unshift @ K @ R @ Kinv @ shift for K, (R, _) in zip(K_src, rel_poses)]))
    b = f32(np.stack([unshift @ K @ t for K, (_, t) in zip(K_src, rel_poses)]))
    B = d = sdepth = None
    if source_depths is not None:
        B = f32(np.stack([unshift @ K_ref @ R.T @ np.linalg.inv(K) @ shift
                          for K, (R, _) in zip(K_src, rel_poses)]))
        d = f32(np.stack([-unshift @ K_ref @ R.T @ t for R, t in rel_poses]))
        sdepth = f32(np.stack(source_depths))
    intr = f32([K_ref[0, 0], K_ref[1, 1], K_ref[0, 2] - 0.5, K_ref[1, 2] - 0.5])
    depth = np.zeros((h, w), np.float32)
    normal = np.zeros((h, w, 3), np.float32)
    total = np.zeros((h, w), np.float32)
    cost = np.zeros((h, w), np.float32)
    init = None if init is None else f32(init)
    init_normal = None if init_normal is None else f32(init_normal)
    ptr = lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p)
    fn = _load().patchmatch
    fn.restype = None
    fn(ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(len(sources)), ptr(ref), ptr(src),
       ptr(A), ptr(b), ptr(intr), ctypes.c_float(zmin), ctypes.c_float(zmax), ptr(init),
       ctypes.c_int(iterations), ctypes.c_uint(seed), ptr(depth), ptr(normal), ptr(total),
       ptr(init_normal), ptr(sdepth), ptr(B), ptr(d), ctypes.c_float(geo_weight),
       ptr(cost))
    return depth, normal, cost


def scaled_view(view, factor):
    """Gray image and intrinsics of a view shrunk by factor (0 < factor <= 1).
    Pixel coordinates are continuous (centre of pixel 0 is 0.5), so the
    intrinsics scale exactly with the image size."""
    gray = view["gray"]
    if factor >= 1:
        return gray, view["K"]
    h, w = gray.shape
    w2, h2 = max(8, round(w * factor)), max(8, round(h * factor))
    small = cv2.resize(gray, (w2, h2), interpolation=cv2.INTER_AREA)
    K = np.diag([w2 / w, h2 / h, 1.0]) @ view["K"]
    return np.ascontiguousarray(small, np.float32), K


def upsample_state(depth, normal, shape):
    """Nearest neighbour copy of a coarse depth and normal map to shape (h, w).
    Nearest keeps depth jumps sharp; the next level refines the result."""
    h, w = shape
    d = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    n = cv2.resize(normal, (w, h), interpolation=cv2.INTER_NEAREST)
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    return np.ascontiguousarray(d, np.float32), np.ascontiguousarray(n, np.float32)


def coarse_to_fine(ref, sources, rel_poses, zmin, zmax, factors, iterations, seed=1,
                   init=None, init_normal=None):
    """Matches on shrunken images first and starts each finer level from the
    previous result. ref and sources are view dicts. factors lists the shrink
    factors of the coarse levels, coarsest first (for example [0.25, 0.5]);
    iterations has one count per coarse level plus a last one for full size.
    Returns depth, normal, cost at full size, like patchmatch. The coarse
    result keeps its worst pixels (no cost cut): a rough guess beats a random
    start for the next level."""
    assert len(iterations) == len(factors) + 1
    depth = normal = None
    for factor, its in zip(factors, iterations):
        g, K = scaled_view(ref, factor)
        srcs = [scaled_view(s, factor) for s in sources]
        kw = {}
        if depth is not None:
            kw["init"], kw["init_normal"] = upsample_state(depth, normal, g.shape)
        depth, normal, _ = patchmatch(g, [s[0] for s in srcs], K, [s[1] for s in srcs],
                                      rel_poses, zmin, zmax, iterations=its, seed=seed, **kw)
    h, w = ref["gray"].shape
    kw = {}
    if depth is not None:
        kw["init"], kw["init_normal"] = upsample_state(depth, normal, (h, w))
    elif init is not None:
        kw["init"] = init
        if init_normal is not None:
            kw["init_normal"] = init_normal
    return patchmatch(ref["gray"], [s["gray"] for s in sources], ref["K"],
                      [s["K"] for s in sources], rel_poses, zmin, zmax,
                      iterations=iterations[-1], seed=seed, **kw)


def median_filter(depth, radius=2):
    """Median over a (2 radius + 1) square window, radius at most 4. Zeros are
    holes: neither used nor filled."""
    depth = np.ascontiguousarray(depth, np.float32)
    out = np.empty_like(depth)
    fn = _load().median_filter
    fn.restype = None
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    fn(ctypes.c_int(depth.shape[1]), ctypes.c_int(depth.shape[0]), ptr(depth),
       ctypes.c_int(radius), ptr(out))
    return out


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
               image_ids=None, log=lambda *_: None, geometric=True, coarse_levels=0,
               coarse_iterations=4, geometric_iterations=None):
    """Returns (views, maps) with maps[image_id] = dict(depth, cost, sources).

    With geometric, a second and shorter pass also asks every depth to agree
    with the source views' own first pass depth. That needs a first pass for
    each source, including sources that are not in image_ids.

    coarse_levels (0 to 3) matches first on images shrunk by 2, 4, 8 with
    coarse_iterations each, and starts the full size first pass from that
    result, so `iterations` then counts full size iterations only. A depth
    prior is not used together with it. geometric_iterations sets the length of
    the second pass (default half of iterations, at least 1)."""
    views = load_views(rec, image_dir, max_size)
    obs = sparse_observations(rec)
    wanted = list(image_ids) if image_ids is not None else sorted(views)

    def neighbours(i):
        src = select_sources(rec, views, obs, i, sources)
        return src if len(obs[i][1]) >= 30 else []

    chosen = {i: neighbours(i) for i in wanted}
    if geometric:
        for j in sorted({j for src in chosen.values() for j in src} - set(chosen)):
            chosen[j] = neighbours(j)
    chosen = {i: src for i, src in chosen.items() if src}

    def match(i, coarse=False, **kw):
        v, src = views[i], chosen[i]
        rel = []
        for j in src:
            R = views[j]["R"] @ v["R"].T
            rel.append((R, views[j]["t"] - R @ v["t"]))
        zmin, zmax = depth_range(v, obs[i][1])
        if coarse:
            factors = [0.5 ** k for k in range(coarse_levels, 0, -1)]
            its = [coarse_iterations] * coarse_levels + [kw.pop("iterations")]
            depth, normal, cost = coarse_to_fine(v, [views[j] for j in src], rel, zmin, zmax,
                                                 factors, its, **kw)
        else:
            depth, normal, cost = patchmatch(v["gray"], [views[j]["gray"] for j in src], v["K"],
                                             [views[j]["K"] for j in src], rel, zmin, zmax, **kw)
        depth[cost > 0.6] = 0
        return depth, normal, cost

    first = {}
    for n, i in enumerate(chosen):
        v = views[i]
        init = prior(v, obs[i][1], *depth_range(v, obs[i][1])) if prior else None
        kw = {}
        if isinstance(init, tuple):                    # prior also proposed normals
            init, kw["init_normal"] = init
        first[i] = match(i, coarse=coarse_levels > 0 and prior is None, init=init,
                         iterations=iterations, seed=i + 1, **kw)
        log(f"[dense] {n + 1}/{len(chosen)} {v['name']}")

    maps = {}
    todo = [i for i in wanted if i in first]
    for n, i in enumerate(todo):
        depth, normal, cost = first[i]
        if geometric:
            unknown = np.zeros_like(depth)
            depth, _, cost = match(
                i, init=depth, init_normal=normal,
                iterations=geometric_iterations or max(1, iterations // 2),
                source_depths=[first[j][0] if j in first else unknown for j in chosen[i]],
                seed=i + 1001)
            log(f"[dense] cross view check {n + 1}/{len(todo)} {views[i]['name']}")
        maps[i] = {"depth": median_filter(depth), "cost": cost, "sources": chosen[i]}
    return views, maps


def _backproject(view, u, v, z):
    K = view["K"]
    cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    return (cam - view["t"]) @ view["R"]


def fuse(views, maps, min_consistent=2, max_reproj=1.5, max_rel_depth=0.01, exclude=None, origins=None):
    """Keep a pixel only if at least min_consistent other depth maps agree with
    it. exclude maps an image id to a boolean mask of pixels that must not become points
    (moving objects). origins, an empty list, receives one (N, 3) array of camera centres per
    chunk of points, in the same order, so a point can later be moved along its own viewing ray.
    Returns (points (N, 3), colors (N, 3) RGB, per image accepted masks)."""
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
        if exclude is not None and i in exclude:
            keep &= ~exclude[i][v0, u0]
        mask = np.zeros(depth.shape, bool)
        mask[v0[keep], u0[keep]] = True
        accepted[i] = mask
        emit = keep & ~used[i][v0, u0]
        points.append(total[emit] / (count[emit, None] + 1))
        if origins is not None:
            origins.append(np.tile(-view["R"].T @ view["t"], (int(emit.sum()), 1)))
        colors.append(view["bgr"][v0[emit], u0[emit], ::-1])
        for j, k, u, v in matched:
            sel = keep[k]
            used[j][v[sel], u[sel]] = True
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), accepted
    return np.concatenate(points), np.concatenate(colors), accepted
