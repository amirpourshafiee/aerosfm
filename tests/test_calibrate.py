import json

import cv2
import numpy as np
import pytest

from ziggurat_sfm import calibrate

W, H = 1280, 720
BOARD = (9, 6)
TRUE_K = np.array([[900.0, 0, 641.0], [0, 900.0, 358.0], [0, 0, 1]])
TRUE_DIST = np.array([-0.18, 0.05, 0.0006, -0.0004, 0.0])      # k1, k2, p1, p2, k3


def views(n=14, seed=0, dist=TRUE_DIST):
    """Corner projections of a board seen from n tilted poses, through the true camera."""
    rng = np.random.default_rng(seed)
    obj = calibrate.board_points(BOARD, 0.03)
    obj_all, img_all = [], []
    for _ in range(n):
        rvec = rng.uniform(-0.5, 0.5, 3)
        tvec = np.array([-0.12, -0.08, 0.0]) + rng.uniform([-0.05, -0.03, 0.5], [0.05, 0.03, 0.8])
        pts, _ = cv2.projectPoints(obj, rvec, tvec, TRUE_K, dist)
        obj_all.append(obj)
        img_all.append(pts.reshape(-1, 2).astype(np.float32))
    return obj_all, img_all


def test_parse_board_rejects_nonsense_and_square_boards():
    assert calibrate.parse_board("9x6") == (9, 6)
    for bad in ("9", "axb", "6x6", "2x5"):
        with pytest.raises(ValueError):
            calibrate.parse_board(bad)


def test_opencv_model_recovers_focal_centre_and_tangential_terms():
    obj, img = views()
    out = calibrate.calibrate(obj, img, (W, H), "OPENCV")
    fx, fy, cx, cy, k1, k2, p1, p2 = out["params"]
    assert fx == pytest.approx(900, rel=0.005) and fy == pytest.approx(900, rel=0.005)
    assert cx == pytest.approx(641.5, abs=1.0) and cy == pytest.approx(358.5, abs=1.0)   # COLMAP: plus 0.5 px
    assert p1 == pytest.approx(0.0006, abs=3e-4) and p2 == pytest.approx(-0.0004, abs=3e-4)
    assert out["rms"] < 0.05 and out["views"] == 14


def test_radial_model_has_five_parameters_and_one_focal_length():
    obj, img = views(dist=np.array([-0.18, 0.05, 0.0, 0.0, 0.0]))
    out = calibrate.calibrate(obj, img, (W, H), "RADIAL")
    assert len(out["params"]) == 5 and out["params"][0] == pytest.approx(900, rel=0.005)
    assert calibrate.hfov_deg(out) == pytest.approx(np.degrees(2 * np.arctan(W / 2 / 900)), abs=0.3)


def test_radial_misses_what_opencv_sees_when_the_lens_is_decentred():
    obj, img = views()                                              # has tangential terms
    radial = calibrate.calibrate(obj, img, (W, H), "RADIAL")["rms"]
    full = calibrate.calibrate(obj, img, (W, H), "OPENCV")["rms"]
    assert radial > 2 * full


def test_too_few_views_and_unknown_models_are_refused():
    obj, img = views(3)
    with pytest.raises(ValueError, match="at least 5"):
        calibrate.calibrate(obj, img, (W, H))
    with pytest.raises(ValueError):
        calibrate.calibrate(*views(), (W, H), "FISHEYE")


def test_corner_detection_finds_a_drawn_board_and_misses_a_blank_image():
    square, cols, rows = 60, BOARD[0] + 1, BOARD[1] + 1
    img = np.full(((rows + 2) * square, (cols + 2) * square), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[(r + 1) * square:(r + 2) * square, (c + 1) * square:(c + 2) * square] = 0
    corners = calibrate.find_corners(img, BOARD)
    assert corners is not None and corners.shape == (BOARD[0] * BOARD[1], 2)
    assert calibrate.find_corners(np.full((300, 300), 128, np.uint8), BOARD) is None


def test_compare_and_the_command_line_round_trip(tmp_path):
    solved = tmp_path / "camera.json"
    solved.write_text(json.dumps({"model": "RADIAL", "width": W, "height": H, "params": [990, 640, 360, 0, 0]}))
    obj, img = views(dist=np.array([-0.18, 0.05, 0.0, 0.0, 0.0]))
    cal = calibrate.calibrate(obj, img, (W, H), "RADIAL")
    assert calibrate.compare(cal, solved) == pytest.approx(10.0, abs=0.8)
    solved.write_text(json.dumps({"model": "RADIAL", "width": 640, "height": 360, "params": [500, 320, 180, 0, 0]}))
    assert calibrate.compare(cal, solved) is None
    assert calibrate.main([str(tmp_path / "nothing"), "--out", str(tmp_path / "c.json")]) == 2
