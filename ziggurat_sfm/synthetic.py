"""Small ray cast drone scene with exact camera and surface ground truth.

World frame is ENU (East, North, Up). Camera frame is x right, y down,
z forward. Used by the tests, where every error can be checked exactly.
"""
import cv2
import numpy as np


def _texture(rng, size=1024):
    tex = np.zeros((size, size), np.float32)
    for cells, amp in ((8, 40), (32, 35), (128, 30), (512, 30)):
        noise = rng.uniform(-1, 1, (cells, cells)).astype(np.float32)
        tex += amp * cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
    for _ in range(600):                              # blobs and corners
        x, y = rng.integers(0, size, 2)
        w, h = rng.integers(4, 30, 2)
        cv2.rectangle(tex, (int(x), int(y)), (int(x + w), int(y + h)),
                      float(rng.uniform(-90, 90)), -1)
    return np.clip(tex + 128, 0, 255).astype(np.uint8)


def make_scene(seed=0, half_extent=60.0, buildings=8):
    """List of rectangles (corner, edge_u, edge_v, texture)."""
    rng = np.random.default_rng(seed)
    e = half_extent
    faces = [(np.array([-e, -e, 0.0]), np.array([2 * e, 0, 0.0]),
              np.array([0, 2 * e, 0.0]), _texture(rng, 2048))]
    for _ in range(buildings):
        cx, cy = rng.uniform(-0.6 * e, 0.6 * e, 2)
        w, d = rng.uniform(6, 14, 2)
        h = rng.uniform(4, 12)
        o = np.array([cx - w / 2, cy - d / 2, 0.0])
        x, y, z = np.array([w, 0, 0.0]), np.array([0, d, 0.0]), np.array([0, 0, h])
        for corner, u, v in ((o + z, x, y), (o, x, z), (o + y, x, z), (o, y, z), (o + x, y, z)):
            faces.append((corner, u, v, _texture(rng, 256)))
    return faces


def look_at(center, target, up_hint=(0.0, 1.0, 0.0)):
    """Rotation camera_from_world for a camera at center looking at target."""
    z = np.asarray(target, float) - np.asarray(center, float)
    z /= np.linalg.norm(z)
    down = -np.asarray(up_hint, float)
    x = np.cross(down, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def render(faces, K, R, C, width, height):
    """Return (gray uint8 image, z depth float32 with 0 where nothing is hit)."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    rays = rays_cam.reshape(-1, 3) @ R            # world directions, z_cam == 1
    depth = np.full(len(rays), np.inf)
    image = np.zeros(len(rays), np.float32)
    for corner, eu, ev, tex in faces:
        n = np.cross(eu, ev)
        denom = rays @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((corner - C) @ n) / denom
        valid = np.isfinite(t) & (t > 0) & (t < depth)
        if not valid.any():
            continue
        idx = np.flatnonzero(valid)
        p = C + rays[idx] * t[idx, None] - corner
        a, b = p @ eu / (eu @ eu), p @ ev / (ev @ ev)
        inside = (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
        idx, a, b = idx[inside], a[inside], b[inside]
        if not len(idx):
            continue
        h, w = tex.shape
        mx = (a * (w - 1)).astype(np.float32).reshape(1, -1)
        my = (b * (h - 1)).astype(np.float32).reshape(1, -1)
        # cv2.remap is limited to 32767 columns per row: sample in chunks.
        vals = np.concatenate([
            cv2.remap(tex, mx[:, i:i + 32000], my[:, i:i + 32000], cv2.INTER_LINEAR)[0]
            for i in range(0, mx.shape[1], 32000)])
        image[idx], depth[idx] = vals, t[idx]
    depth[~np.isfinite(depth)] = 0
    return (image.reshape(height, width).astype(np.uint8),
            depth.reshape(height, width).astype(np.float32))


def lawnmower(rows=3, cols=6, spacing=(10.0, 16.0), altitude=50.0, tilt=0.08, seed=1,
              turn_around=False):
    """Near nadir survey poses [(R, C)] in flight order. turn_around: the drone
    yaws 180 degrees on every other line, as real survey flights do."""
    rng = np.random.default_rng(seed)
    poses = []
    for r in range(rows):
        xs = (np.arange(cols) - (cols - 1) / 2) * spacing[0]
        for x in (xs if r % 2 == 0 else xs[::-1]):
            y = (r - (rows - 1) / 2) * spacing[1]
            C = np.array([x, y, altitude]) + rng.normal(0, 0.4, 3)
            target = np.array([C[0], C[1], 0.0]) + np.append(
                rng.normal(0, tilt * altitude, 2), 0.0)
            up = (0.0, -1.0, 0.0) if turn_around and r % 2 else (0.0, 1.0, 0.0)
            poses.append((look_at(C, target, up), C))
    return poses


def model_from_poses(poses, n_points=400, seed=0, cameras=1, half=70.0,
                     params=(1000.0, 500.0, 400.0, 0.01, -0.002), size=(1000, 800)):
    """A finished pycolmap model with exact observations, without images:
    RADIAL camera(s) with params, the given (R, C) poses, random ground points
    0 to 8 m high. For tests of anything that reads a finished model."""
    import pycolmap

    W, H = size
    rng = np.random.default_rng(seed)
    rec = pycolmap.Reconstruction()
    cams = []
    for cid in range(1, cameras + 1):
        cam = pycolmap.Camera(model="RADIAL", width=W, height=H, params=list(params), camera_id=cid)
        rec.add_camera_with_trivial_rig(cam)
        cams.append(cam)
    X = np.c_[rng.uniform(-half, half, (n_points, 2)), rng.uniform(0, 8, n_points)]
    seen = {k: [] for k in range(len(poses))}               # image -> [(point, xy)]
    for k, (R, C) in enumerate(poses):
        xc = (X - C) @ R.T
        uv = np.asarray(cams[k % cameras].img_from_cam(np.where(xc[:, 2:] > 0, xc, 1.0)))
        inside = (xc[:, 2] > 0) & (uv >= 0).all(1) & (uv[:, 0] < W) & (uv[:, 1] < H)
        seen[k] = [(j, uv[j]) for j in np.flatnonzero(inside)]
    tracks = {}
    for k, (R, C) in enumerate(poses):
        image = pycolmap.Image(name=f"{k}.png",
                               points2D=pycolmap.Point2DList([pycolmap.Point2D(xy) for _, xy in seen[k]]),
                               camera_id=k % cameras + 1, image_id=k + 1)
        rec.add_image_with_trivial_frame(image, pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ C))
        for idx, (j, _) in enumerate(seen[k]):
            tracks.setdefault(j, []).append((k + 1, idx))
    for j, elements in tracks.items():
        if len(elements) >= 2:
            track = pycolmap.Track()
            for image_id, idx in elements:
                track.add_element(image_id, idx)
            rec.add_point3D(X[j], track)
    return rec
