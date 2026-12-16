"""A true orthophoto (map style top view) from the registered photos and the surface heights.

Every output pixel is a ground position (x, y) with the height z read from the surface grid. That
3D point is projected into each photo that sees it and the colours are blended with weights
that favour views that look straight down at the surface, so roofs stay put and walls fold away,
unlike a plain top view of coloured points. Heights come from the same grid the viewer meshes,
so the texture and mesh line up exactly.

Limits: there is no occlusion test, so the ground right behind a tall building may pick up a
little roof colour from steep views; strong nadir weighting keeps this small. Each photo gets one
brightness gain per channel to reduce seams, which is not a full colour balance."""
import cv2
import numpy as np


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


def build_orthophoto(rec, field, centre, images_dir, max_side=3072, power=6.0, log=None):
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
    Z = _bilinear(near.astype(np.float32), cx_.astype(np.float32), cy_.astype(np.float32))
    inside = valid[np.clip(np.round(cy_).astype(int), 0, ny - 1), np.clip(np.round(cx_).astype(int), 0, nx - 1)]
    # unit surface normal for the view weight
    gzy, gzx = np.gradient(near.astype(np.float32), cell)
    nxg = _bilinear(-gzx, cx_.astype(np.float32), cy_.astype(np.float32))
    nyg = _bilinear(-gzy, cx_.astype(np.float32), cy_.astype(np.float32))
    nrm = np.sqrt(nxg * nxg + nyg * nyg + 1.0)
    nxg, nyg, nzg = nxg / nrm, nyg / nrm, 1.0 / nrm
    world = np.stack([X + centre[0], Y + centre[1], Z + centre[2]], -1).astype(np.float64)

    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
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
        rays = []
        for c in corners:
            ray = np.append(np.asarray(cam.cam_from_img(c)), 1.0) if np.size(cam.cam_from_img(c)) == 2 else np.asarray(cam.cam_from_img(c))
            rays.append(R.T @ ray)
        pts_f = []
        for r in rays:
            if r[2] >= -1e-6:
                pts_f = None
                break
            s = (zmed - C[2]) / r[2]
            pts_f.append(C + s * r)
        if pts_f is None:
            continue                                            # camera not looking down
        pts_f = np.array(pts_f) - centre
        c0 = max(int(np.floor((pts_f[:, 0].min() - xmin) / px)) - 2, 0)
        c1 = min(int(np.ceil((pts_f[:, 0].max() - xmin) / px)) + 2, W)
        r0 = max(int(np.floor((ymax - pts_f[:, 1].max()) / px)) - 2, 0)
        r1 = min(int(np.ceil((ymax - pts_f[:, 1].min()) / px)) + 2, H)
        if c1 <= c0 or r1 <= r0:
            continue
        sl = (slice(r0, r1), slice(c0, c1))
        P = world[sl].reshape(-1, 3)
        pc = (R @ P.T).T + t
        u, v = _project(cam, pc)
        u, v = u * sx, v * sy
        good = np.isfinite(u) & (u >= 1) & (u < img.shape[1] - 2) & (v >= 1) & (v < img.shape[0] - 2)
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
        w = np.where(good & inside[sl].ravel(), w, 0).astype(np.float32)
        if w.max() <= 0:
            continue
        mapx = np.where(good, u, 0).reshape(r1 - r0, c1 - c0).astype(np.float32)
        mapy = np.where(good, v, 0).reshape(r1 - r0, c1 - c0).astype(np.float32)
        col = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR).astype(np.float32)
        gain = np.clip(target / np.maximum(means[im.name], 1.0), 0.75, 1.33).astype(np.float32)
        w2 = w.reshape(r1 - r0, c1 - c0)
        acc[sl] += col * gain * w2[..., None]
        wsum[sl] += w2
        used += 1
        if log:
            log(f"[ortho] {used} photos used")
    cover = wsum > 1e-9
    out = np.zeros((H, W, 3), np.uint8)
    out[cover] = np.clip(acc[cover] / wsum[cover, None], 0, 255).astype(np.uint8)
    # holes and the border: the surface's own colours, so there are no black patches
    rgb = cv2.resize(field["rgb"][..., ::-1], None, fx=cell / px, fy=cell / px, interpolation=cv2.INTER_LINEAR)
    fy0 = int(round((ymax - (field["y0"] + ny * cell)) / px))
    base = np.zeros((H, W, 3), np.uint8)
    yy0, xx0 = max(-fy0, 0), 0
    ox = int(round((field["x0"] - xmin) / px))
    # place the resized colour grid (south up in the grid, flip to north up)
    flipped = rgb[::-1]
    h2, w2_ = flipped.shape[:2]
    top = fy0
    sy0, sx0 = max(-top, 0), max(-ox, 0)
    dy0, dx0 = max(top, 0), max(ox, 0)
    hh, ww = min(h2 - sy0, H - dy0), min(w2_ - sx0, W - dx0)
    if hh > 0 and ww > 0:
        base[dy0:dy0 + hh, dx0:dx0 + ww] = flipped[sy0:sy0 + hh, sx0:sx0 + ww]
    out[~cover] = base[~cover]
    geo = {"width": W, "height": H, "xmin": float(xmin), "ymax": float(ymax), "px": float(px),
           "photos": used, "covered": float(cover.mean())}
    return out, geo
