"""Field of view from the metadata of a video file, when the camera wrote its lens there.

Phones and some cameras store the 35 mm equivalent focal length in the container tags. Most
drones do not (DJI clips carry a model handler and a position, but no lens), and a re-encoded
clip loses even that, so this often finds nothing. It never guesses a lens from a model name."""
import json
import math
import subprocess

FULL_FRAME_DIAGONAL_MM = 43.27     # a 36 by 24 mm frame


def equivalent_focal_mm(tags):
    """The 35 mm equivalent focal length in millimetres from a dict of tags, or None. Matches keys
    that mention a 35 mm equivalent focal length, such as Apple's
    com.apple.quicktime.camera.focal_length.35mm_equivalent."""
    for key, value in (tags or {}).items():
        k = str(key).lower().replace(" ", "").replace("_", "").replace("-", "")
        if "35mm" in k and "focal" in k:
            try:
                mm = float(str(value).lower().replace("mm", "").strip())
            except ValueError:
                continue
            if 5.0 <= mm <= 400.0:
                return mm
    return None


def hfov_from_equivalent(focal_mm, width, height):
    """Horizontal field of view in degrees. The 35 mm equivalent is defined on the frame diagonal,
    so the diagonal angle is turned into the horizontal one through the image's aspect ratio."""
    half_diag = math.atan(FULL_FRAME_DIAGONAL_MM / 2 / focal_mm)
    half_h = math.atan(math.tan(half_diag) * width / math.hypot(width, height))
    return math.degrees(2 * half_h)


def read_tags(video):
    """All container and stream tags of a video as one dict (empty when ffprobe is unavailable)."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                              "stream_tags:format_tags", "-of", "json", str(video)],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        info = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    tags = dict(info.get("format", {}).get("tags", {}))
    for stream in info.get("streams", []):
        tags.update(stream.get("tags", {}))
    return tags


def video_hfov(video, width, height):
    """Horizontal field of view in degrees from the video's tags, or None when it has no lens."""
    mm = equivalent_focal_mm(read_tags(video))
    return hfov_from_equivalent(mm, width, height) if mm else None
