"""A ruler made of shadows has to read right on a world with known heights."""
import datetime
import pathlib
import sys

import numpy as np
import pytest

from ziggurat_sfm import products, shadows

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import shadow_scale  # noqa: E402


def _utc(*when):
    return datetime.datetime(*when, tzinfo=datetime.timezone.utc).timestamp()


def test_sun_position_matches_astronomy():
    # June solstice, noon on the Greenwich meridian: 90 - 40 + 23.44 high, due south.
    azimuth, elevation = shadows.sun_position(_utc(2022, 6, 21, 12, 1, 40), 40.0, 0.0)
    assert elevation == pytest.approx(73.44, abs=0.1)
    assert azimuth == pytest.approx(180, abs=0.5)
    # March equinox near solar noon on the equator: overhead.
    assert shadows.sun_position(_utc(2022, 3, 20, 12, 7, 30), 0.0, 0.0)[1] > 89.5
    # East in the morning, west in the afternoon, north at noon down under.
    assert 45 < shadows.sun_position(_utc(2022, 6, 21, 7), 40.0, 0.0)[0] < 135
    assert 225 < shadows.sun_position(_utc(2022, 6, 21, 17), 40.0, 0.0)[0] < 315
    north = shadows.sun_position(_utc(2022, 6, 21, 12, 1, 40), -35.0, 0.0)[0]
    assert min(north, 360 - north) < 0.5


AZIMUTH, ELEVATION, CELL = 200.0, 55.0, 0.25
ORIGIN = (0.0, 100.0)                                     # west, north edge of the grid
BOXES = [(x, y, 8.0, 7.0, h) for (x, y), h in zip(
    [(x, y) for x in (8, 30, 52, 74) for y in (10, 32, 54, 76)],
    np.linspace(4.0, 11.0, 16))]                          # west, south, width, depth, height


def _toward_sun():
    return np.array([np.sin(np.radians(AZIMUTH)), np.cos(np.radians(AZIMUTH))])


def _surface(xy):
    """True height at positions xy (..., 2)."""
    height = np.zeros(xy.shape[:-1])
    for west, south, width, depth, h in BOXES:
        inside = ((xy[..., 0] >= west) & (xy[..., 0] < west + width)
                  & (xy[..., 1] >= south) & (xy[..., 1] < south + depth))
        height[inside] = h
    return height


def _photo(points, edge_xy=None, away=None):
    """What a straight down camera sees: bright when the sun reaches the surface."""
    xy = np.asarray(points)[:, :2]
    top = _surface(xy)
    distance = np.arange(0.02, 12.0, 0.02)
    ray = xy[:, None, :] + distance[None, :, None] * _toward_sun()
    shaded = (_surface(ray) > top[:, None] + distance * np.tan(np.radians(ELEVATION))).any(axis=1)
    noise = np.random.default_rng(len(xy)).normal(0, 3, len(xy))
    return np.where(shaded, 40.0, 180.0) + noise


def _height_map(fat=2):
    """The true surface with roofs grown outward, as dense stereo tends to do."""
    import cv2
    col, row = np.meshgrid(np.arange(400), np.arange(400))
    xy = np.stack([ORIGIN[0] + (col + 0.5) * CELL, ORIGIN[1] - (row + 0.5) * CELL], -1)
    height = _surface(xy).astype(np.float32)
    return cv2.dilate(height, np.ones((2 * fat + 1, 2 * fat + 1)))


def _measure(dsm, stretch=1.0):
    edges = shadows.casters(dsm * stretch, CELL, ORIGIN, AZIMUTH, ELEVATION)
    true = dict(edges, height=edges["height"] / stretch)
    length = shadows.measure(true, _photo, reach=12.0)
    return shadows.fit_scale(length, edges["height"], ELEVATION, edges["xy"]), edges, length


def test_casters_are_the_walls_facing_away_from_the_sun():
    edges = shadows.casters(_height_map(fat=0), CELL, ORIGIN, AZIMUTH, ELEVATION)
    assert len(edges["xy"]) > 100
    np.testing.assert_allclose(edges["direction"][0], -_toward_sun())
    np.testing.assert_allclose(edges["predicted"],
                               edges["height"] / np.tan(np.radians(ELEVATION)))
    for x, y in edges["xy"]:
        west, south, width, depth, _ = next(
            b for b in BOXES if b[0] - 1 < x < b[0] + b[2] + 1 and b[1] - 1 < y < b[1] + b[3] + 1)
        assert y > south + depth - 1 or x > west + width - 1        # north or east wall


def test_vegetation_is_skipped():
    dsm = _height_map(fat=0)
    edges = shadows.casters(dsm, CELL, ORIGIN, AZIMUTH, ELEVATION,
                            skip=np.ones(dsm.shape, bool))
    assert len(edges["xy"]) == 0


@pytest.mark.parametrize("fat", [0, 2])
def test_true_heights_read_one_even_with_fat_roofs(fat):
    fit, _, _ = _measure(_height_map(fat))
    assert fit["edges"] > 100
    assert fit["scale"] == pytest.approx(1.0, abs=0.02)


def test_stretched_heights_are_caught():
    """The positive control: a known error must come out as that error."""
    fit, _, _ = _measure(_height_map(), stretch=1.15)
    assert fit["scale"] == pytest.approx(1 / 1.15, abs=0.02)


def test_profiles_give_edges_and_refuse_noise():
    step = 0.05
    x = np.arange(0.1, 8.0, step)
    profile = np.where(x < 2.3, 40.0, 180.0)
    assert shadows.shadow_length(profile, step, x[0]) == pytest.approx(2.3, abs=step)
    # A brighter surface further on must not drag the edge outward.
    ramp = np.interp(x, [0, 2.0, 2.6, 4, 4.1, 8], [40, 40, 140, 140, 250, 250])
    assert shadows.shadow_length(ramp, step, x[0]) == pytest.approx(2.3, abs=2 * step)
    assert shadows.roof_edge(profile[::-1], step, 0.0) == pytest.approx(
        step * len(x) - 2.3, abs=2 * step)
    rng = np.random.default_rng(0)
    flat = 100 + rng.normal(0, 5, len(x))
    assert shadows.shadow_length(flat, step, x[0]) is None
    assert shadows.roof_edge(flat, step, 0.0) is None
    assert shadows.shadow_length(np.full(len(x), np.nan), step, x[0]) is None


def test_too_few_edges_is_not_an_answer():
    assert shadows.fit_scale(np.full(50, np.nan), np.ones(50), 60.0, np.zeros((50, 2))) is None


def test_height_map_files_read_back_in_place(tmp_path):
    rng = np.random.default_rng(1)
    points = np.c_[rng.uniform(-20, 20, (4000, 2)), rng.uniform(0, 5, 4000)]
    colors = np.tile(np.uint8([60, 160, 50]), (4000, 1))             # RGB, leafy
    products.write_products(tmp_path, points, colors, cell=1.0)
    dsm, cell, (west, north) = shadow_scale.load_map(tmp_path)
    assert cell == 1.0
    assert west == pytest.approx(points[:, 0].min())
    assert north == pytest.approx(points[:, 1].max())
    green = shadow_scale.vegetation(tmp_path)
    assert green.shape == dsm.shape and green[np.isfinite(dsm)].all()


def test_image_sampler_projects_into_the_photo(reconstruction, scene):
    rec = reconstruction[0]
    sample = shadows.ImageSampler(rec, scene["dir"])
    width, height = scene["size"]
    ramp = np.tile((np.arange(width) // 4).astype(np.uint8), (height, 1))
    for image_id in rec.reg_image_ids():          # brightness now encodes the column
        sample.cache[rec.image(image_id).name] = ramp
    points = np.array([rec.point3D(p).xyz for p in list(rec.point3D_ids())[:20]])
    hits = 0
    for point in points:
        away = np.array([1.0, 0.0])
        value = sample(point[None], point[:2], away)[0]
        if not np.isfinite(value):
            continue
        offsets = sample.centers[:, :2] - point[:2]
        columns = []
        for k, image_id in enumerate(sample.ids):
            pixel = rec.image(image_id).project_point(point)
            if offsets[k] @ away > 0 and pixel is not None:
                columns.append((pixel[0] - 0.5) // 4)
        assert min(abs(value - c) for c in columns) <= 1
        hits += 1
    assert hits > 10
    assert np.isnan(sample(points[:1], np.array([1e6, 0.0]), np.array([1.0, 0.0]))).all()
