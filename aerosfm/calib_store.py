"""Remember good camera calibrations and reuse them on flights that cannot
solve their own focal length.

A flight whose focal length is well fixed (focal uncertainty at or below the
warning threshold, see focal_check) adds its calibration to a small JSON store,
keyed by camera identity and image size. A later flight with the same camera
that triggers the weak focal warning is solved again with that calibration held
fixed. On the UAVScenes town flights this took the depth error against the laser
from 1.8 to about 0.2 percent (docs/results.md, "Reuse a camera calibration").

The camera identity comes from EXIF (make, model, body serial number). Photos
without EXIF (extracted video frames, the UAVScenes images) need an explicit
camera id: matching on image size alone could hand one camera's lens to
another camera with the same sensor size.
"""
import datetime
import json
import pathlib

VERSION = 1


def camera_key(image_path, camera_id=None):
    """Store key for the camera that took image_path, or None if the camera
    cannot be identified (no EXIF identity and no camera_id)."""
    from PIL import Image

    with Image.open(image_path) as im:
        size = f"{im.size[0]}x{im.size[1]}"
        exif = im.getexif()
        ident = [str(exif.get(tag, "")).strip("\x00 ") for tag in (0x010F, 0x0110)]  # make, model
        serial = str(exif.get_ifd(0x8769).get(0xA431, "")).strip("\x00 ")             # body serial
    if camera_id:
        return f"{camera_id}|{size}"
    if not any(ident):
        return None
    return "|".join([*ident, serial or "-", size])


def _read(path):
    path = pathlib.Path(path)
    if not path.exists():
        return {"version": VERSION, "cameras": {}}
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("cameras"), dict):
        raise ValueError(f"{path} is not a calibration store")
    return data


def lookup(path, key):
    """Stored calibration for key, or None."""
    if key is None:
        return None
    return _read(path)["cameras"].get(key)


def remember(path, key, camera, focal_sigma_pct, threshold_pct, source):
    """Store camera ({model, width, height, params}) under key if its focal
    length was well fixed and it beats what is stored. Returns True if stored."""
    if key is None or focal_sigma_pct is None or focal_sigma_pct > threshold_pct:
        return False
    data = _read(path)
    old = data["cameras"].get(key)
    if old is not None and old["focal_sigma_pct"] <= focal_sigma_pct:
        return False
    data["cameras"][key] = dict(camera, focal_sigma_pct=float(focal_sigma_pct), source=str(source),
                                saved=datetime.date.today().isoformat())
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)                                  # never leave a half written store
    return True


def camera_of(rec):
    cam = next(iter(rec.cameras.values()))
    return {"model": cam.model.name, "width": int(cam.width), "height": int(cam.height),
            "params": [float(v) for v in cam.params]}
