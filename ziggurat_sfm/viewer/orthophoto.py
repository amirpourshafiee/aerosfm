"""A true orthophoto (map style top view) from the registered photos and the surface heights.

Every output pixel is a ground position (x, y) with the height z read from the surface grid. That
3D point is projected into each photo that sees it and the colours are blended with weights
that favour views that look straight down at the surface, so roofs stay put and walls fold away,
unlike a plain top view of coloured points. Heights come from the same grid the viewer meshes,
so the texture and mesh line up exactly.

Occlusion: for every photo the surface cells are splatted into a coarse depth buffer (nearest
camera depth per cell). A ground position whose depth is clearly behind that buffer is hidden from
that photo and gets weight zero, so the ground beside a building no longer takes roof or wall
colour from a steep view that actually sees the roof edge in front of it.

Holes: cells the dense cloud left empty, if the survey encloses them (holes up to about
`hole_reach` metres across), get the height of the nearest measured cell and are textured from the
photos like any other cell. What no photo sees (hidden from every view) is inpainted from its
coloured neighbours. Only the border outside the survey keeps the surface's own colours or stays
black.

Limits: the visibility test uses the height grid, so overhangs and tree crowns are handled as
solid surfaces; the depth tolerance (`occlusion_tol`) trades a few wrongly kept pixels at roof
edges against wrongly dropped ones on steep slopes. Each photo gets one brightness gain per
channel to reduce seams, which is not a full colour balance."""
import cv2
import numpy as np


def _corner_ray(cam, corner):
    """Viewing ray (camera frame) through an image corner. A strongly distorted model can fail to
    invert at the corners (COLMAP returns None), then the distortion is ignored there: the ray only
    bounds the footprint, the per-pixel projection decides which pixels are used."""
    ray = cam.cam_from_img(corner)
    ray = None if ray is None else np.asarray(ray, np.float64).ravel()
    if ray is None or ray.size not in (2, 3) or not np.all(np.isfinite(ray)):
        p = np.asarray(cam.params, np.float64)
        f, cx, cy = (p[0], p[1], p[2]) if len(p) in (3, 4, 5) and cam.model.name != "PINHOLE" else (p[0], p[2], p[3])
        ray = np.array([(corner[0] - cx) / f, (corner[1] - cy) / f])
    return np.append(ray, 1.0) if ray.size == 2 else ray


def _footprint(rays, C, zmed, centre, xmin, ymax, px, W, H):
    """Raster window (c0, c1, r0, r1) a photo can colour. When every corner ray meets the ground
    plane it is their bounding box. An oblique photo has sky in it, some rays never meet the
    ground, the footprint is unbounded and the window is the whole raster (the projection test
    picks the pixels). None when no ray points down."""
    hits = [C + ((zmed - C[2]) / r[2]) * r for r in rays if r[2] < -1e-6]
    if not hits:
        return None
    if len(hits) < len(rays):
        return 0, W, 0, H
    pts = np.array(hits) - centre
    return (max(int(np.floor((pts[:, 0].min() - xmin) / px)) - 2, 0),
            min(int(np.ceil((pts[:, 0].max() - xmin) / px)) + 2, W),
            max(int(np.floor((ymax - pts[:, 1].max()) / px)) - 2, 0),
            min(int(np.ceil((ymax - pts[:, 1].min()) / px)) + 2, H))


def _project(cam, pts):
    """Pixel coordinates of camera frame points (n, 3) for the common COLMAP models. Points
    behind the camera give NaN."""
    z = pts[:, 2]
    ok = z > 1e-6
    x = np.where(ok, pts[:, 0] / np.where(ok, z, 1), 0.0)
    y = np.where(ok, pts[:, 1] / np.where(ok, z, 1), 0.0)
    p = np.asarray(cam.params, np.float64)
    name = str(cam.model_name) if hasattr(cam, "model_name") else str(cam.model).split(".")[-1]
    name = name.split(".")[-1]
    r2 = x * x + y * y
    if name == "SIMPLE_PINHOLE":
        f, cx, cy = p; d = 1.0; fx = fy = f
    elif name == "PINHOLE":
        fx, fy, cx, cy = p; d = 1.0
    elif name == "SIMPLE_RADIAL":
        f, cx, cy, k = p; fx = fy = f; d = 1 + k * r2
    elif name == "RADIAL":
        f, cx, cy, k1, k2 = p; fx = fy = f; d = 1 + k1 * r2 + k2 * r2 * r2
    elif name == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        d = 1 + k1 * r2 + k2 * r2 * r2
        u = fx * (x * d + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx
        v = fy * (y * d + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy
        return np.where(ok, u, np.nan), np.where(ok, v, np.nan)
    else:
        raise ValueError(f"camera model {name} is not supported by the orthophoto")
    return np.where(ok, fx * x * d + cx, np.nan), np.where(ok, fy * y * d + cy, np.nan)


def _bilinear(grid, gx, gy):
    h, w = grid.shape
    gx = np.clip(gx, 0, w - 1.001)
    gy = np.clip(gy, 0, h - 1.001)
    x0, y0 = gx.astype(np.int32), gy.astype(np.int32)
    fx, fy = gx - x0, gy - y0
    return (grid[y0, x0] * (1 - fx) * (1 - fy) + grid[y0, x0 + 1] * fx * (1 - fy)
            + grid[y0 + 1, x0] * (1 - fx) * fy + grid[y0 + 1, x0 + 1] * fx * fy)


def _reach_radius(hole_reach, cell, max_cells=64):
    """Closing radius in cells. `hole_reach` is in model units, but a model without GPS has an
    arbitrary scale (video input), where 15 units can be thousands of cells and the structuring
    element then needs gigabytes. The radius is capped (64 cells is 16 m at a 0.25 m cell)."""
    return int(min(max(int(np.ceil(hole_reach / cell)), 1), max_cells))


def _visible(depth, u, v, o_depth, o_u, o_v, shape, zscale=0.25, tol=(0.6, 0.01)):
    """True where a query point is not hidden behind the nearest occluder seen from the same camera.
    `depth, u, v` are the query points' camera z and pixel position, `o_*` the same for the points
    that may hide others (measured surface cells plus extra points along steep walls) and `shape`
    the photo's (h, w)."""
    zh, zw = max(int(shape[0] * zscale), 2), max(int(shape[1] * zscale), 2)

    def cell(a, n):
        return np.clip((np.nan_to_num(a) * zscale).astype(np.int32), 0, n - 1)

    buf = np.full((zh, zw), 1e9, np.float32)
    if len(o_depth):
        order = np.argsort(-o_depth, kind="stable")                # far first, the nearest write wins
        buf[cell(o_v, zh)[order], cell(o_u, zw)[order]] = o_depth[order]
        buf = cv2.erode(buf, np.ones((3, 3), np.uint8))           # close the gaps between splats
    return depth <= buf[cell(v, zh), cell(u, zw)] + tol[0] + tol[1] * depth


def _wall_points(Z, inside, px, step=0.25, max_steps=96):
    """Extra occluder points along steep steps between neighbouring raster cells (building walls
    and cliffs), which a height grid stores as a jump and a depth buffer would see through.
    Returns rows, cols, x offset, y offset (in cells) and heights for the interpolated points."""
    out = []
    for dy, dx in ((0, 1), (1, 0)):
        a = Z[:Z.shape[0] - dy, :Z.shape[1] - dx]
        b = Z[dy:, dx:]
        both = inside[:Z.shape[0] - dy, :Z.shape[1] - dx] & inside[dy:, dx:]
        dz = b - a
        rr, cc = np.nonzero(both & (np.abs(dz) > max(2 * px, step)))
        if not len(rr):
            continue
        d = dz[rr, cc]
        k = np.minimum(np.ceil(np.abs(d) / step).astype(np.int64), max_steps)
        rep = np.repeat(np.arange(len(rr)), k)
        f = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k) + 0.5) / np.repeat(k, k)
        out.append((rr[rep], cc[rep], f * dx, f * dy, a[rr, cc][rep] + f * d[rep]))
    if not out:
        z = np.zeros(0)
        return z.astype(np.int64), z.astype(np.int64), z.astype(np.float32), z.astype(np.float32), z.astype(np.float32)
    return tuple(np.concatenate([o[i] for o in out]) for i in range(5))


def build_orthophoto(rec, field, centre, images_dir, max_side=3072, power=6.0, log=None,
                     occlusion=True, hole_reach=15.0, occlusion_tol=(0.6, 0.01)):
    """Returns (bgr uint8 raster, geo dict) or None. `field` is the surface grid in coordinates
    relative to `centre` (the viewer's scene centre); the raster is north up."""
    import pathlib

    z = field["z"]
    valid = ~np.isnan(z)
    if not valid.any():
        return None
    cell, nx, ny = field["cell"], field["nx"], field["ny"]
    xs, ys = np.where(valid.any(0))[0], np.where(valid.any(1))[0]
    xmin, xmax = field["x0"] + xs.min() * cell, field["x0"] + (xs.max() + 1) * cell
    ymin, ymax = field["y0"] + ys.min() * cell, field["y0"] + (ys.max() + 1) * cell
    px = max(max(xmax - xmin, ymax - ymin) / max_side, cell / 6)
    W, H = int(np.ceil((xmax - xmin) / px)), int(np.ceil((ymax - ymin) / px))
    gx = xmin + (np.arange(W) + 0.5) * px
    gy = ymax - (np.arange(H) + 0.5) * px                        # row 0 is the north edge
    X, Y = np.meshgrid(gx, gy)
    cx_, cy_ = (X - field["x0"]) / cell - 0.5, (Y - field["y0"]) / cell - 0.5
    zfill = np.where(valid, z, np.nan)
    near = np.nan_to_num(zfill, nan=float(np.nanmedian(z)))
    # empty cells within `hole_reach` of a measured one get that neighbour's height, so photos can
    # texture them; the cells further out (the outside of the survey) stay empty
    reach_cells = np.zeros_like(valid)
    if hole_reach > 0 and not valid.all():
        from scipy import ndimage

        dist, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
        # only holes the survey encloses: a morphological closing leaves the outer border alone
        rad = _reach_radius(hole_reach, cell)
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
        disk = yy * yy + xx * xx <= rad * rad
        padded = np.pad(valid, rad)
        closed = ndimage.binary_closing(padded, structure=disk)[rad:-rad, rad:-rad]
        reach_cells = closed & ~valid
        near = np.where(reach_cells, z[iy, ix], near)
    usable = valid | reach_cells
    Z = _bilinear(near.astype(np.float32), cx_.astype(np.float32), cy_.astype(np.float32))
    ci, cj = np.clip(np.round(cy_).astype(int), 0, ny - 1), np.clip(np.round(cx_).astype(int), 0, nx - 1)
    inside = valid[ci, cj]                                       # measured by the dense cloud
    reach = usable[ci, cj]                                       # measured or a hole worth filling
    # unit surface normal for the view weight
    gzy, gzx = np.gradient(near.astype(np.float32), cell)
    nxg = _bilinear(-gzx, cx_.astype(np.float32), cy_.astype(np.float32))
    nyg = _bilinear(-gzy, cx_.astype(np.float32), cy_.astype(np.float32))
    nrm = np.sqrt(nxg * nxg + nyg * nyg + 1.0)
    nxg, nyg, nzg = nxg / nrm, nyg / nrm, 1.0 / nrm
    world = np.stack([X + centre[0], Y + centre[1], Z + centre[2]], -1).astype(np.float64)

    if occlusion:
        wr, wc, wdx, wdy, wz = _wall_points(Z, inside, px)
        wall_xyz = np.stack([X[wr, wc] + wdx * px + centre[0], Y[wr, wc] - wdy * px + centre[1],
                             wz + centre[2]], 1).astype(np.float64)

    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    # the same blend without the visibility test: a fallback for ground that every photo's test
    # calls hidden, which on noisy roofs is usually the test being wrong rather than the roof hidden
    acc_any = np.zeros((H, W, 3), np.float32) if occlusion else None
    wsum_any = np.zeros((H, W), np.float32) if occlusion else None
    ims = sorted(rec.images.values(), key=lambda i: i.name)
    # one brightness gain per photo: bring every photo's mean colour to the common mean
    means = {}
    for im in ims:
        path = pathlib.Path(images_dir) / im.name
        if not path.exists():
            continue
        small = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
        if small is not None:
            means[im.name] = small.reshape(-1, 3).mean(0)
    if not means:
        return None
    target = np.mean(list(means.values()), axis=0)
    used = 0
    for im in ims:
        if im.name not in means:
            continue
        cam = rec.cameras[im.camera_id]
        img = cv2.imread(str(pathlib.Path(images_dir) / im.name), cv2.IMREAD_COLOR)
        if img is None:
            continue
        sx, sy = img.shape[1] / cam.width, img.shape[0] / cam.height
        pose = im.cam_from_world()
        R = np.asarray(pose.rotation.matrix(), np.float64)
        t = np.asarray(pose.translation, np.float64)
        C = -R.T @ t
        # restrict to the footprint: rays through the image corners meet the median height plane
        zmed = float(np.median(Z[inside])) + centre[2]
        corners = np.array([[0, 0], [cam.width, 0], [cam.width, cam.height], [0, cam.height]], np.float64)
        rays = [R.T @ _corner_ray(cam, c) for c in corners]
        box = _footprint(rays, C, zmed, centre, xmin, ymax, px, W, H)
        if box is None:
            continue                                            # camera looks up
        c0, c1, r0, r1 = box
        if c1 <= c0 or r1 <= r0:
            continue
        sl = (slice(r0, r1), slice(c0, c1))
        P = world[sl].reshape(-1, 3)
        pc = (R @ P.T).T + t
        u, v = _project(cam, pc)
        u, v = u * sx, v * sy
        good = (pc[:, 2] > 0) & np.isfinite(u) & (u >= 1) & (u < img.shape[1] - 2) & (v >= 1) & (v < img.shape[0] - 2)
        if not good.any():
            continue
        to_cam = C - P
        dist = np.linalg.norm(to_cam, axis=1)
        to_cam /= dist[:, None]
        nrm_ = np.stack([nxg[sl].ravel(), nyg[sl].ravel(), nzg[sl].ravel()], 1)
        ndv = np.clip((to_cam * nrm_).sum(1), 0, 1)             # faces the camera
        nadir = np.clip(to_cam[:, 2], 0, 1)                      # looks straight down
        edge = np.minimum.reduce([u, v, img.shape[1] - 1 - u, img.shape[0] - 1 - v])
        feather = np.clip(edge / (0.08 * min(img.shape[:2])), 0, 1)
        w = (ndv * nadir ** 2) ** (power / 2) * feather
        seen = good & reach[sl].ravel()
        w_any = np.where(seen, w, 0).astype(np.float32)
        if occlusion:
            ins = inside[sl].ravel() & good
            wsel = (wr >= r0) & (wr < r1) & (wc >= c0) & (wc < c1)
            wpc = (R @ wall_xyz[wsel].T).T + t
            wu, wv = _project(cam, wpc)
            o_d = np.concatenate([pc[ins, 2], wpc[:, 2]])
            o_u = np.concatenate([u[ins], wu * sx])
            o_v = np.concatenate([v[ins], wv * sy])
            okw = np.isfinite(o_u) & np.isfinite(o_v) & (o_d > 0)
            seen &= _visible(pc[:, 2], u, v, o_d[okw], o_u[okw], o_v[okw], img.shape[:2], tol=occlusion_tol)
        w = np.where(seen, w, 0).astype(np.float32)
        if w_any.max() <= 0:
            continue
        mapx = np.where(good, u, 0).reshape(r1 - r0, c1 - c0).astype(np.float32)
        mapy = np.where(good, v, 0).reshape(r1 - r0, c1 - c0).astype(np.float32)
        col = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR).astype(np.float32)
        gain = np.clip(target / np.maximum(means[im.name], 1.0), 0.75, 1.33).astype(np.float32)
        w2 = w.reshape(r1 - r0, c1 - c0)
        acc[sl] += col * gain * w2[..., None]
        wsum[sl] += w2
        if occlusion:
            w3 = w_any.reshape(r1 - r0, c1 - c0)
            acc_any[sl] += col * gain * w3[..., None]
            wsum_any[sl] += w3
        used += 1
        if log:
            log(f"[ortho] {used} photos used")
    if occlusion:
        lost = (wsum <= 1e-9) & (wsum_any > 1e-9)
        acc[lost], wsum[lost] = acc_any[lost], wsum_any[lost]
        del acc_any, wsum_any
    cover = wsum > 1e-9
    out = np.zeros((H, W, 3), np.uint8)
    out[cover] = np.clip(acc[cover] / wsum[cover, None], 0, 255).astype(np.uint8)
    # what no photo sees but lies inside the survey: inpaint from the coloured neighbours
    gap = reach & ~cover
    if gap.any() and cover.any():
        k = 2 if max(H, W) > 1200 else 1
        small = cv2.resize(out, (W // k, H // k), interpolation=cv2.INTER_AREA) if k > 1 else out
        msk = cv2.resize(gap.astype(np.uint8), (W // k, H // k), interpolation=cv2.INTER_NEAREST) if k > 1 else gap.astype(np.uint8)
        fixed = cv2.inpaint(small, msk, 4, cv2.INPAINT_TELEA)
        if k > 1:
            fixed = cv2.resize(fixed, (W, H), interpolation=cv2.INTER_LINEAR)
        out[gap] = fixed[gap]
    # the border outside the survey: the surface's own colours (black where the grid is empty)
    rgb = cv2.resize(field["rgb"][..., ::-1], None, fx=cell / px, fy=cell / px, interpolation=cv2.INTER_LINEAR)
    fy0 = int(round((ymax - (field["y0"] + ny * cell)) / px))
    base = np.zeros((H, W, 3), np.uint8)
    ox = int(round((field["x0"] - xmin) / px))
    flipped = rgb[::-1]                                          # grid is south up, the raster north up
    h2, w2_ = flipped.shape[:2]
    top = fy0
    sy0, sx0 = max(-top, 0), max(-ox, 0)
    dy0, dx0 = max(top, 0), max(ox, 0)
    hh, ww = min(h2 - sy0, H - dy0), min(w2_ - sx0, W - dx0)
    if hh > 0 and ww > 0:
        base[dy0:dy0 + hh, dx0:dx0 + ww] = flipped[sy0:sy0 + hh, sx0:sx0 + ww]
    rest = ~cover & ~gap
    out[rest] = base[rest]
    geo = {"width": W, "height": H, "xmin": float(xmin), "ymax": float(ymax), "px": float(px),
           "photos": used, "covered": float((cover | gap).mean())}
    return out, geo
