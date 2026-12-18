import math

import pytest

from ziggurat_sfm import lens


def test_equivalent_focal_is_read_from_apple_and_plain_tags_and_ignores_junk():
    assert lens.equivalent_focal_mm({"com.apple.quicktime.camera.focal_length.35mm_equivalent": "26"}) == 26
    assert lens.equivalent_focal_mm({"FocalLengthIn35mmFilm": "24 mm"}) == 24
    assert lens.equivalent_focal_mm({"handler_name": "DJI.AVC", "location": "+04.6-074.0/"}) is None
    assert lens.equivalent_focal_mm({"focal_length.35mm": "oops"}) is None
    assert lens.equivalent_focal_mm({"focal_length.35mm": "2"}) is None       # outside any real lens


def test_hfov_from_a_35mm_equivalent_matches_the_known_cases():
    # 24 mm on a 3:2 full frame is 73.7 degrees horizontal
    assert lens.hfov_from_equivalent(24, 3, 2) == pytest.approx(73.74, abs=0.05)
    # the diagonal angle of a 24 mm lens is 84.1 degrees whatever the aspect
    w, h = 16, 9
    half_h = math.radians(lens.hfov_from_equivalent(24, w, h) / 2)
    diag = 2 * math.atan(math.tan(half_h) * math.hypot(w, h) / w)
    assert math.degrees(diag) == pytest.approx(84.1, abs=0.1)


def test_a_file_without_ffprobe_or_tags_gives_no_lens(tmp_path):
    f = tmp_path / "missing.mp4"
    assert lens.read_tags(f) == {}
    assert lens.video_hfov(f, 1920, 1080) is None


def test_a_real_clip_with_an_apple_lens_tag_is_read_back(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    clip = tmp_path / "t.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=5",
                    "-t", "1", "-movflags", "use_metadata_tags", "-metadata",
                    "com.apple.quicktime.camera.focal_length.35mm_equivalent=26", str(clip)], check=True)
    assert lens.video_hfov(clip, 1920, 1080) == pytest.approx(71.9, abs=0.2)
