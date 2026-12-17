import inspect

import pycolmap

from ziggurat_sfm import mapping, pipeline


def test_incremental_mapping_gets_the_global_adjustment_ratio(monkeypatch, tmp_path):
    seen = {}

    def fake(db, images, out, opts):
        seen["frames"] = opts.ba_global_frames_ratio
        seen["points"] = opts.ba_global_points_ratio
        return {}

    monkeypatch.setattr(pycolmap, "incremental_mapping", fake)
    mapping.run_incremental(tmp_path / "d.db", tmp_path, tmp_path / "o")
    assert seen == {"frames": 1.1, "points": 1.1}              # COLMAP's own default
    mapping.run_incremental(tmp_path / "d.db", tmp_path, tmp_path / "o", global_ba_ratio=1.5)
    assert seen == {"frames": 1.5, "points": 1.5}


def test_config_ratio_reaches_every_incremental_mapping_call():
    src = inspect.getsource(pipeline._map)
    assert src.count("global_ba_ratio=cfg.ba_global_ratio") == 3
    assert pipeline.Config().ba_global_ratio == 1.5


def test_command_line_ba_ratio():
    from ziggurat_sfm import cli
    parser = cli.build_parser()
    assert parser.parse_args(["in", "--out", "o"]).ba_ratio == 1.5
    assert parser.parse_args(["in", "--out", "o", "--ba-ratio", "1.1"]).ba_ratio == 1.1
    assert "ba_global_ratio=args.ba_ratio" in inspect.getsource(cli)
