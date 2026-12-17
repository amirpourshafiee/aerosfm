import cv2
import numpy as np
import pytest

from ziggurat_sfm import geodesy, keyframes, telemetry
from ziggurat_sfm.synthetic import _texture


def test_ecef_reference_points():
    np.testing.assert_allclose(geodesy.geodetic_to_ecef(0, 0, 0), [geodesy.A, 0, 0], atol=1e-6)
    b = geodesy.A * (1 - geodesy.F)
    np.testing.assert_allclose(geodesy.geodetic_to_ecef(90, 0, 0), [0, 0, b], atol=1e-6)


def test_enu_meter_scale_at_equator():
    east = geodesy.geodetic_to_enu(0.0, 0.001, 0.0, (0, 0, 0))
    north = geodesy.geodetic_to_enu(0.001, 0.0, 0.0, (0, 0, 0))
    assert east[0] == pytest.approx(111.320, abs=0.01)
    assert north[1] == pytest.approx(110.574, abs=0.01)


def test_enu_altitude_is_up():
    p = geodesy.geodetic_to_enu(37.5, -122.0, 130.0, (37.5, -122.0, 30.0))
    np.testing.assert_allclose(p, [0, 0, 100], atol=1e-6)


SRT = """1
00:00:00,000 --> 00:00:00,033
[latitude: 37.500000] [longtitude: -122.000000] [rel_alt: 50.0 abs_alt: 80.5]

2
00:00:01,000 --> 00:00:01,033
[latitude: 37.500100] [longitude: -122.000200] [altitude: 81.0]

3
00:00:02,000 --> 00:00:02,033
[latitude: 0.000000] [longitude: 0.000000] [altitude: 0]

4
00:00:03,500 --> 00:00:04,000
GPS (-122.000300, 37.500200, 17) BAROMETER:52.3
"""


def test_parse_dji_srt_variants_and_no_fix():
    t = telemetry.parse_dji_srt(SRT)
    assert t.shape == (3, 4)                    # the (0, 0) block is dropped
    np.testing.assert_allclose(t[0], [0.0, 37.5, -122.0, 80.5])
    np.testing.assert_allclose(t[2], [3.5, 37.5002, -122.0003, 52.3])


def test_interpolate_track_marks_gaps():
    track = np.array([[0, 10.0, 20.0, 1.0], [1, 11.0, 21.0, 2.0]])
    out = telemetry.interpolate_track(track, [0.5, 30.0], max_gap=2.0)
    np.testing.assert_allclose(out[0], [10.5, 20.5, 1.5])
    assert np.isnan(out[1]).all()


def _pan_video(path, n=120, step=6, blurred=()):
    tex = _texture(np.random.default_rng(0), 2048)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for i in range(n):
        crop = tex[500:980, 100 + i * step:740 + i * step]
        if i in blurred:
            crop = cv2.GaussianBlur(crop, (0, 0), 4)
        vw.write(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
    vw.release()


def test_keyframes_follow_parallax(tmp_path):
    _pan_video(tmp_path / "v.avi")               # 714 px of travel in total
    kf = keyframes.select_keyframes(tmp_path / "v.avi", tmp_path / "out", min_shift=0.15)
    idx = [k[2] for k in kf]
    travel = np.diff(idx) * 6 / 640
    assert 5 <= len(kf) <= 9
    assert travel.min() > 0.10 and travel.max() < 0.25
    assert all((tmp_path / "out" / k[0]).exists() for k in kf)


def test_keyframes_skip_blurred_frames(tmp_path):
    blurred = set(range(0, 120, 2))              # every second frame is blurry
    _pan_video(tmp_path / "v.avi", blurred=blurred)
    kf = keyframes.select_keyframes(tmp_path / "v.avi", tmp_path / "out", min_shift=0.15)
    assert kf and not blurred.intersection(k[2] for k in kf)


def test_keyframes_missing_video(tmp_path):
    with pytest.raises(IOError):
        keyframes.select_keyframes(tmp_path / "nope.mp4", tmp_path / "out")
