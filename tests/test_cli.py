import cv2
import numpy as np

from ziggurat_sfm import cli
from ziggurat_sfm.synthetic import _texture


def _video(path, n=90):
    tex = _texture(np.random.default_rng(0), 2048)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for i in range(n):
        vw.write(cv2.cvtColor(tex[500:980, 100 + i * 8:740 + i * 8], cv2.COLOR_GRAY2BGR))
    vw.release()


def _srt(path, seconds=4):
    blocks = [f"{s + 1}\n00:00:{s:02d},000 --> 00:00:{s:02d},999\n"
              f"[latitude: {37.5 + s * 1e-4:.6f}] [longitude: -122.000000] [altitude: 80.0]\n"
              for s in range(seconds)]
    path.write_text("\n".join(blocks))


def test_video_and_srt_become_georeferenced_keyframes(tmp_path):
    _video(tmp_path / "flight.avi")
    _srt(tmp_path / "flight.srt")
    image_dir, names, geo = cli.load_input(tmp_path / "flight.avi", tmp_path / "out",
                                           srt=tmp_path / "flight.srt", min_shift=0.15)
    assert len(names) >= 3 and set(geo) == set(names)
    assert all((image_dir / n).exists() for n in names)
    enu, origin = cli.to_enu(geo)
    north = [enu[n][1] for n in names]
    assert origin[0] == geo[names[0]][0]
    assert north == sorted(north) and north[-1] > 20          # flying north


def test_photo_folder_without_gps(tmp_path):
    for i in (2, 0, 1):
        cv2.imwrite(str(tmp_path / f"p{i}.jpg"), np.zeros((8, 8), np.uint8))
    _, names, geo = cli.load_input(tmp_path, tmp_path / "out")
    assert names == ["p0.jpg", "p1.jpg", "p2.jpg"] and geo == {}
    assert cli.to_enu(geo) == ({}, None)
