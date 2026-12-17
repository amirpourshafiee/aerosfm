import pycolmap

from ziggurat_sfm import features, pipeline


def test_default_cache_name_is_the_old_one():
    assert features.sift_cache_name("RADIAL", 1600) == "sift_RADIAL_1600.db"


def test_other_settings_get_their_own_cache_name():
    names = {features.sift_cache_name("RADIAL", 1600, f, o)
             for f in (8192, 4096) for o in (-1, 0)}
    assert len(names) == 4
    assert features.sift_cache_name("RADIAL", 1600, 8192, 0) == "sift_RADIAL_1600_o0.db"
    assert features.sift_cache_name("RADIAL", 1200, 4096, 0) == "sift_RADIAL_1200_f4096_o0.db"


def test_extract_sift_passes_the_options_to_colmap(monkeypatch, tmp_path):
    seen = {}

    def fake(db, images, **kw):
        o = kw["extraction_options"]
        seen.update(first_octave=o.sift.first_octave, max_features=o.sift.max_num_features,
                    size=o.max_image_size)

    monkeypatch.setattr(pycolmap, "extract_features", fake)
    features.extract_sift(tmp_path / "a.db", tmp_path, ["x.jpg"], "RADIAL", 1200, 4096, 0)
    assert seen == {"first_octave": 0, "max_features": 4096, "size": 1200}
    features.extract_sift(tmp_path / "b.db", tmp_path, ["x.jpg"])
    assert seen["first_octave"] == -1 and seen["max_features"] == 8192


def test_config_has_the_sift_options_and_the_pipeline_passes_them_on():
    import inspect
    cfg = pipeline.Config()
    assert cfg.sift_first_octave == -1 and cfg.max_features == 8192
    assert "cfg.max_features, cfg.sift_first_octave" in inspect.getsource(pipeline.reconstruct)


def test_command_line_fast_sift_reaches_the_config():
    import inspect
    from ziggurat_sfm import cli
    parser = cli.build_parser()
    assert parser.parse_args(["in", "--out", "o"]).fast_sift is False
    assert parser.parse_args(["in", "--out", "o", "--fast-sift"]).fast_sift is True
    assert "sift_first_octave=0 if args.fast_sift else -1" in inspect.getsource(cli)
