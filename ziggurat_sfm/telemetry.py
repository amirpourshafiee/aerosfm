"""Read drone position telemetry: DJI SRT subtitles, CSV logs, photo EXIF.

SRT is the SubRip subtitle format. DJI drones write one next to each video with
per frame GPS (Global Positioning System) fields. EXIF (Exchangeable Image File
Format) is the metadata block inside still photos.
"""
import csv
import re

import numpy as np

_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
_NUM = r"(-?\d+(?:\.\d+)?)"
_LAT = re.compile(r"\[latitude\s*:\s*" + _NUM, re.I)
# Some DJI firmware spells it "longtitude".
_LON = re.compile(r"\[long(?:t)?itude\s*:\s*" + _NUM, re.I)
_ABS = re.compile(r"abs_alt\s*:\s*" + _NUM, re.I)
_ALT = re.compile(r"\[altitude\s*:\s*" + _NUM, re.I)
_OLD = re.compile(r"GPS\s*\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*,\s*" + _NUM, re.I)
_BARO = re.compile(r"BAROMETER\s*:\s*" + _NUM, re.I)


def parse_dji_srt(text):
    """Return an array of rows [seconds, lat, lon, alt]. Rows without a GPS
    fix (0, 0) are dropped."""
    rows = []
    for block in re.split(r"\r?\n\s*\r?\n", text):
        t = _TIME.search(block)
        if not t:
            continue
        h, m, s, ms = t.groups()
        seconds = int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 10 ** len(ms)
        lat, lon = _LAT.search(block), _LON.search(block)
        if lat and lon:
            alt = _ABS.search(block) or _ALT.search(block)
            row = [seconds, float(lat.group(1)), float(lon.group(1)),
                   float(alt.group(1)) if alt else 0.0]
        else:
            old = _OLD.search(block)          # GPS(lon, lat, satellites)
            if not old:
                continue
            baro = _BARO.search(block)
            row = [seconds, float(old.group(2)), float(old.group(1)),
                   float(baro.group(1)) if baro else 0.0]
        if abs(row[1]) < 1e-9 and abs(row[2]) < 1e-9:
            continue
        rows.append(row)
    return np.array(rows, dtype=float).reshape(-1, 4)


def read_csv_track(path, time_col="time", lat_col="lat", lon_col="lon", alt_col="alt"):
    with open(path, newline="") as fh:
        rows = [[float(r[time_col]), float(r[lat_col]), float(r[lon_col]), float(r[alt_col])]
                for r in csv.DictReader(fh)]
    out = np.array(rows, dtype=float).reshape(-1, 4)
    return out[np.argsort(out[:, 0])]


def interpolate_track(track, times, max_gap=2.0):
    """Linear interpolation of [t, lat, lon, alt] rows at the given times.
    Times farther than max_gap seconds from any sample return NaN."""
    times = np.asarray(times, dtype=float)
    out = np.stack([np.interp(times, track[:, 0], track[:, i]) for i in (1, 2, 3)], axis=1)
    idx = np.clip(np.searchsorted(track[:, 0], times), 1, max(len(track) - 1, 1))
    idx = np.minimum(idx, len(track) - 1)
    gap = np.minimum(np.abs(times - track[idx, 0]), np.abs(times - track[idx - 1, 0]))
    out[gap > max_gap] = np.nan
    return out


def read_exif_gps(path):
    """(lat, lon, alt) from photo metadata, or None."""
    from PIL import Image

    with Image.open(path) as im:
        gps = im.getexif().get_ifd(0x8825)
    if not gps or 2 not in gps or 4 not in gps:
        return None

    def degrees(v, ref):
        d = float(v[0]) + float(v[1]) / 60.0 + float(v[2]) / 3600.0
        return -d if ref in ("S", "W") else d

    alt = float(gps.get(6, 0.0))
    if gps.get(5) in (1, b"\x01"):
        alt = -alt
    return degrees(gps[2], gps.get(1, "N")), degrees(gps[4], gps.get(3, "E")), alt
