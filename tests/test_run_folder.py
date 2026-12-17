import json
import re

import pytest

from ziggurat_sfm import run


def test_source_checks(tmp_path):
    assert "does not exist" in run.check_source(tmp_path / "nope")
    (tmp_path / "a.jpg").write_bytes(b"x")
    assert "at least 3" in run.check_source(tmp_path)
    (tmp_path / "notes.txt").write_text("x")
    f = tmp_path / "notes.txt"
    assert "neither" in run.check_source(f)
    assert run.check_source(tmp_path / "x.mp4") is not None          # missing
    (tmp_path / "x.mp4").write_bytes(b"x")
    assert run.check_source(tmp_path / "x.mp4") is None


def test_bad_source_exits_with_an_error(tmp_path, capsys):
    assert run.main([str(tmp_path / "missing")]) == 2
    assert "error" in capsys.readouterr().err


def test_a_folder_of_photos_becomes_a_viewer_page(scene, tmp_path, capsys):
    out = tmp_path / "result"
    code = run.main([str(scene["dir"]), "--out", str(out), "--quick", "--no-open",
                     "--max-image-size", "640"])
    assert code == 0
    page = out / "viewer.html"
    assert page.exists()
    meta = json.loads(re.search(r'id="meta">(.*?)</script>', page.read_text(encoding="utf-8"), re.S).group(1))
    assert len(meta["cameras"]) >= 10 and meta["sparse_count"] > 100
    assert "quick, sparse only" in capsys.readouterr().out
    assert (out / "sfm" / "sparse").is_dir()


def test_default_output_is_next_to_the_source(scene, tmp_path, monkeypatch):
    seen = {}
    from ziggurat_sfm import cli

    monkeypatch.setattr(cli, "main", lambda argv: seen.setdefault("argv", argv) and 1)
    run.main([str(scene["dir"]), "--no-open"])
    argv = seen["argv"]
    assert argv[argv.index("--out") + 1].endswith(scene["dir"].name + "_ziggurat_sfm")
    assert "--dense" in argv                                   # full run is the default


def test_extra_options_pass_through(scene, monkeypatch):
    seen = {}
    from ziggurat_sfm import cli

    monkeypatch.setattr(cli, "main", lambda argv: seen.setdefault("argv", argv) and 1)
    run.main([str(scene["dir"]), "--hfov", "84", "--gps-sigma", "0.03", "0.05"])
    assert seen["argv"][-5:] == ["--hfov", "84", "--gps-sigma", "0.03", "0.05"]
