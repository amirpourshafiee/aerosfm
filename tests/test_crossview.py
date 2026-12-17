"""Cross view geometry check, median filter, and the score that judges edges."""
import pathlib
import sys

import numpy as np
import pytest

from ziggurat_sfm import cli, synthetic
from ziggurat_sfm.dense import mvs

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import eval_dense  # noqa: E402

K = np.array([[280.0, 0, 160], [0, 280.0, 120], [0, 0, 1]])
CENTERS = [(0, 0), (6, 1), (-6, -1), (1, 6), (-1, -6)]


def _views():
    faces = synthetic.make_scene(seed=0)
    out = []
    for x, y in CENTERS:
        C = np.array([x, y, 45.0])
        R = synthetic.look_at(C, (x * 0.3, y * 0.3, 0))
        gray, depth = synthetic.render(faces, K, R, C, 320, 240)
        out.append((gray.astype(np.float32) / 255, depth.astype(np.float32), R, -R @ C))
    return out


@pytest.fixture(scope="module")
def scene():
    views = _views()
    _, truth, R0, t0 = views[0]
    rel = [(R @ R0.T, t - R @ R0.T @ t0) for _, _, R, t in views[1:]]
    return views, rel, truth


def _accuracy(depth, truth, tol=0.01):
    inner = np.s_[10:-10, 10:-10]
    d, t = depth[inner], truth[inner]
    return float((np.abs(d - t) < tol * t).mean())


def _run(views, rel, images=None, **kw):
    images = images or [v[0] for v in views]
    return mvs.patchmatch(images[0], images[1:], K, [K] * 4, rel, 30.0, 55.0, **kw)


def test_geometry_alone_finds_the_depth_when_the_images_say_nothing(scene):
    """Checks the reprojection math both ways: with unrelated noise as images,
    only the sources' depth maps can lead the search to the right place."""
    views, rel, truth = scene
    rng = np.random.default_rng(0)
    noise = [rng.uniform(0, 1, v[0].shape).astype(np.float32) for v in views]
    depths = [v[1] for v in views[1:]]
    blind = _run(views, rel, noise, iterations=6)[0]
    guided = _run(views, rel, noise, iterations=6, source_depths=depths, geo_weight=5.0)[0]
    assert _accuracy(blind, truth) < 0.2
    assert _accuracy(guided, truth) > 0.7


def test_second_pass_resumes_and_does_not_get_worse(scene):
    views, rel, truth = scene
    first = _run(views, rel, iterations=3)
    depths = [v[1] for v in views[1:]]
    again = _run(views, rel, iterations=0, init=first[0], init_normal=first[1])
    np.testing.assert_allclose(again[0], first[0], rtol=1e-6)
    second = _run(views, rel, iterations=2, init=first[0], init_normal=first[1],
                  source_depths=depths)
    assert _accuracy(second[0], truth) >= _accuracy(first[0], truth)
    assert second[2].max() <= 2.0                      # image cost only, no geometry


def test_median_removes_spikes_keeps_jumps_and_leaves_holes():
    depth = np.full((40, 60), 50.0, np.float32)
    depth[:, :30] = 40.0
    truth = depth.copy()
    depth[10, 10], depth[20, 45] = 75.0, 12.0          # lone mistakes
    depth[5:9, 50:55] = 0                              # a hole
    out = mvs.median_filter(depth)
    np.testing.assert_array_equal(out == 0, depth == 0)
    np.testing.assert_array_equal(out[out > 0], truth[out > 0])


def test_single_source_is_accepted(scene):
    views, rel, truth = scene
    depth, _, cost = mvs.patchmatch(views[0][0], [views[1][0]], K, [K], rel[:1], 30.0, 55.0,
                                    source_depths=[views[1][1]])
    assert _accuracy(depth, truth) > 0.5 and np.median(cost) < 0.3


def test_edge_score_counts_only_points_beside_a_jump():
    u, v = np.meshgrid(np.arange(0, 100, 2), np.arange(0, 20, 2))
    u, v = u.ravel(), v.ravel()
    z = np.where(u < 50, 40.0, 50.0)
    edge = eval_dense.near_jump(u, v, z, 6)
    assert edge[u == 48].all() and not edge[u < 40].any() and not edge[u > 60].any()
    ours = z.copy()
    ours[edge] += 3.0
    row = eval_dense.depth_errors([(ours, z, edge)])
    assert row["edge_over_2m"] == 1.0 and row["flat_median_m"] == pytest.approx(0, abs=1e-9)
    assert row["edge_share"] == pytest.approx(edge.mean())


def test_depth_maps_runs_both_passes_and_covers_missing_sources(tmp_path, monkeypatch):
    """Asking for one view must still give its sources a first pass of their own."""
    views = _views()
    loaded = {i: {"name": f"{i}.png", "K": K, "R": R, "t": t, "gray": g,
                  "bgr": np.zeros((*g.shape, 3), np.uint8)}
              for i, (g, _, R, t) in enumerate(views)}
    monkeypatch.setattr(mvs, "load_views", lambda *a: loaded)
    monkeypatch.setattr(mvs, "sparse_observations",
                        lambda rec: {i: (set(), np.ones(50)) for i in loaded})
    monkeypatch.setattr(mvs, "select_sources",
                        lambda rec, v, o, i, n: [j for j in loaded if j != i][:n])
    monkeypatch.setattr(mvs, "depth_range", lambda view, obs: (30.0, 55.0))
    lines = []
    _, one = mvs.depth_maps(None, tmp_path, image_ids=[0], log=lines.append)
    assert list(one) == [0] and one[0]["sources"] == [1, 2, 3, 4]
    assert sum("cross view" in line for line in lines) == 1 and len(lines) == 6
    assert _accuracy(one[0]["depth"], views[0][1]) > 0.8
    lines.clear()
    _, single = mvs.depth_maps(None, tmp_path, image_ids=[0], log=lines.append, geometric=False)
    assert list(single) == [0] and len(lines) == 1


def test_command_line_can_turn_the_second_pass_off():
    parser = cli.build_parser()
    assert parser.parse_args(["in", "--out", "o", "--dense"]).single_pass is False
    assert parser.parse_args(["in", "--out", "o", "--dense", "--single-pass"]).single_pass is True
