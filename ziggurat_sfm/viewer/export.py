"""Pack a COLMAP model (and optionally a dense point cloud) into one HTML file.

The page needs no server and no internet: the three.js based viewer, the points,
the camera poses, small thumbnails and the SIFT keypoints of every image are all
inside the file. Positions are stored relative to the scene centre so that 32 bit
floats stay precise even for large georeferenced coordinates.
"""
import base64
import io
import json
import pathlib

import numpy as np

_HERE = pathlib.Path(__file__).parent
_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4",
              "uint": "<u4", "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1",
              "int16": "<i2", "uint16": "<u2", "int32": "<i4", "uint32": "<u4",
              "float32": "<f4", "float64": "<f8"}
NONE = 0xFFFFFFFF


def read_ply(path, max_points=None, seed=0):
    """Binary little endian PLY with x, y, z and optional red, green, blue.
    Returns (points float64 (n, 3), colors uint8 (n, 3), total_points_in_file)."""
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        props, count, fmt = [], 0, None
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: header ends early")
            words = line.decode("ascii", "replace").split()
            if words[:1] == ["format"]:
                fmt = words[1]
            elif words[:2] == ["element", "vertex"]:
                count = int(words[2])
            elif words[:1] == ["element"] and count:
                break                          # a later element (faces): ignore
            elif words[:1] == ["property"] and count:
                if words[1] == "list":
                    raise ValueError("PLY vertex lists are not supported")
                props.append((words[2], _PLY_TYPES[words[1]]))
            elif words[:1] == ["end_header"]:
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: only binary_little_endian PLY is supported, got {fmt}")
        names = [p[0] for p in props]
        if not {"x", "y", "z"} <= set(names):
            raise ValueError(f"{path}: no x, y, z properties")
        data = np.fromfile(fh, dtype=np.dtype(props), count=count)
    total = len(data)
    if max_points and total > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(total, max_points, replace=False))
        data = data[keep]
    pts = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    if {"red", "green", "blue"} <= set(names):
        cols = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8)
    else:
        cols = np.full((len(pts), 3), 200, np.uint8)
    return pts, cols, total


def _thumbnail(path, size, quality):
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = min(1.0, size / max(im.size))
        if scale < 1.0:
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        return buf.getvalue(), im.size


class _Blob:
    """Concatenates arrays and bytes, remembering where each one starts."""

    def __init__(self):
        self.parts, self.size, self.index = [], 0, {}

    def add(self, name, data):
        data = data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes()
        pad = (-self.size) % 4                    # keep every typed array 4 byte aligned
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        self.index[name] = [self.size, len(data)]
        self.parts.append(data)
        self.size += len(data)

    def bytes(self):
        return b"".join(self.parts)


def camera_focal(cam):
    """Focal length in pixels. Models with two focal lengths (OPENCV) give the horizontal one,
    where pycolmap's Camera.focal_length refuses to answer."""
    return float(cam.params[cam.focal_length_idxs()[0]])


def clean_errors(values, cap=1000.0):
    """Reprojection errors as float32 that are always finite. A point COLMAP never refined can
    carry an infinite or astronomically large error, which made the metadata invalid JSON (the
    page then never loaded) and the mean meaningless."""
    e = np.asarray(values, np.float64)
    e = np.where(np.isfinite(e), e, cap)
    return np.clip(e, 0.0, cap).astype(np.float32)


def build_scene(sparse_dir, images_dir=None, dense_ply=None, max_dense=1_200_000,
                thumb_size=480, thumb_quality=72, max_unmatched=2500, title=None,
                units="m", seed=0, surface=True, surface_cells=400_000, shapes=True,
                ortho=True, ortho_size=3072):
    """Returns (meta dict, blob bytes) describing the scene."""
    import pycolmap

    sparse_dir = pathlib.Path(sparse_dir)
    rec = pycolmap.Reconstruction(str(sparse_dir))
    if rec.num_points3D() == 0 or rec.num_images() == 0:
        raise ValueError(f"{sparse_dir}: the model has no registered images or points")
    rng = np.random.default_rng(seed)
    blob = _Blob()

    ids = np.array(sorted(rec.points3D.keys()), np.uint64)
    pts = np.array([rec.points3D[int(i)].xyz for i in ids], np.float64)
    cols = np.array([rec.points3D[int(i)].color for i in ids], np.uint8)
    err = clean_errors([rec.points3D[int(i)].error for i in ids])
    track = np.minimum(np.array([rec.points3D[int(i)].track.length() for i in ids]), 65535)
    row = {int(i): k for k, i in enumerate(ids)}

    centre = np.median(pts, axis=0)
    blob.add("sparse_xyz", (pts - centre).astype(np.float32))
    blob.add("sparse_rgb", cols)
    blob.add("sparse_err", err)
    blob.add("sparse_track", track.astype(np.uint16))

    dense_total = dense_kept = 0
    surface_meta = None
    if dense_ply:
        full, full_cols, dense_total = read_ply(dense_ply, None, seed)
        full -= centre
        if surface:
            from .surface import build_heightfield, triangles

            field = build_heightfield(full, full_cols, max_cells=surface_cells, shapes=shapes)
            if field is not None and triangles(field) > 0:
                blob.add("surface_z", field["z"])
                blob.add("surface_rgb", field["rgb"])
                surface_meta = {k: field[k] for k in ("nx", "ny", "x0", "y0", "cell")}
                surface_meta.update(triangles=triangles(field), stats=field["stats"])
                if ortho and images_dir:
                    from .orthophoto import build_orthophoto

                    try:
                        res = build_orthophoto(rec, field, centre, images_dir, max_side=ortho_size)
                    except (ValueError, RuntimeError) as exc:
                        print(f"[warn] no orthophoto: {exc}")
                        res = None
                    if res is not None:
                        import cv2

                        img, geo = res
                        ok_, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 86])
                        blob.add("ortho_jpg", jpg.tobytes())
                        surface_meta["ortho"] = geo
        keep = np.arange(len(full))
        if len(full) > max_dense:
            keep = np.sort(np.random.default_rng(seed).choice(len(full), max_dense, replace=False))
        dense_kept = len(keep)
        blob.add("dense_xyz", full[keep].astype(np.float32))
        blob.add("dense_rgb", full_cols[keep])
        del full, full_cols

    cameras = []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        cam = rec.cameras[im.camera_id]
        pose = im.cam_from_world()
        rot = np.asarray(pose.rotation.matrix(), np.float64)       # camera from world
        centre_cam = -rot.T @ np.asarray(pose.translation, np.float64)
        entry = {"name": im.name, "centre": (centre_cam - centre).tolist(),
                 "rot": rot.T.reshape(-1).tolist(),                # world from camera, row major
                 "width": cam.width, "height": cam.height, "focal": camera_focal(cam)}
        xy_all = np.array([p.xy for p in im.points2D], np.float64).reshape(-1, 2)
        has = np.array([p.has_point3D() for p in im.points2D], bool)
        tri = np.flatnonzero(has)
        rest = np.flatnonzero(~has)
        if len(rest) > max_unmatched:
            rest = np.sort(rng.choice(rest, max_unmatched, replace=False))
        order = np.concatenate([tri, rest])
        xy = np.clip(np.round(xy_all[order]), 0, 65535).astype(np.uint16)
        pid = np.array([row.get(int(im.points2D[k].point3D_id), NONE) for k in tri], np.uint32)
        key = f"cam{len(cameras)}"
        blob.add(key + "_kp", xy)
        blob.add(key + "_pid", pid)
        entry.update(kp=key + "_kp", pid=key + "_pid", keypoints=int(len(xy_all)),
                     triangulated=int(len(tri)), shown=int(len(order)))
        if images_dir:
            path = pathlib.Path(images_dir) / im.name
            if path.exists():
                data, size = _thumbnail(path, thumb_size, thumb_quality)
                blob.add(key + "_jpg", data)
                entry.update(thumb=key + "_jpg", thumb_size=list(size))
        cameras.append(entry)

    meta = {"title": title or sparse_dir.parent.name or "reconstruction", "units": units,
            "sparse_count": int(len(pts)), "dense_count": int(dense_kept),
            "dense_total": int(dense_total), "surface": surface_meta,
            "mean_error": float(err.mean()), "mean_track": float(track.mean()),
            "cameras": cameras, "blob": blob.index,
            "bounds": {"min": (pts.min(0) - centre).tolist(), "max": (pts.max(0) - centre).tolist()},
            "origin": centre.tolist()}
    return meta, blob.bytes()


def view_mode(sparse_dir):
    """How the pipeline oriented the model (nadir, oblique, upright, georeferenced), or None."""
    try:
        report = json.loads((pathlib.Path(sparse_dir).parent / "report.json").read_text())
        return report.get("view_mode")
    except (OSError, ValueError):
        return None


# A height map cannot hold walls: for side-on footage the dense cloud is the better first view.
OPEN_ON_DENSE = ("(()=>{const s=document.getElementById('l-surface'),d=document.getElementById('l-dense');"
                 "if(s&&d&&!s.disabled&&!d.disabled){s.checked=false;s.dispatchEvent(new Event('change'));"
                 "d.checked=true;d.dispatchEvent(new Event('change'));}})();")


def write_viewer(out_path, sparse_dir, **kwargs):
    """Writes the HTML file and returns its path."""
    meta, blob = build_scene(sparse_dir, **kwargs)
    template = (_HERE / "template.html").read_text(encoding="utf-8")
    script = (_HERE / "viewer.js").read_text(encoding="utf-8")
    style = (_HERE / "viewer.css").read_text(encoding="utf-8")
    if view_mode(sparse_dir) == "upright":
        script += "\n" + OPEN_ON_DENSE
    meta_json = json.dumps(meta, separators=(",", ":")).replace("</", "<\\/")
    html = (template.replace("/*STYLE*/", style)
            .replace("<!--META-->", meta_json)
            .replace("<!--BLOB-->", base64.b64encode(blob).decode("ascii"))
            .replace("/*SCRIPT*/", script.replace("</script", "<\\/script")))
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
