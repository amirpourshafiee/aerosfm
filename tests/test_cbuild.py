import ctypes

import pytest

from ziggurat_sfm import cbuild


def _src(tmp_path):
    p = tmp_path / "add.c"
    p.write_text("int add(int a, int b) { return a + b; }\n")
    return p


def test_compiles_and_runs(tmp_path):
    out = tmp_path / "add.so"
    cmd = cbuild.compile_library(_src(tmp_path), out)
    lib = ctypes.CDLL(str(out))
    assert lib.add(2, 3) == 5 and cmd[0]


def test_falls_back_when_openmp_is_missing(tmp_path, monkeypatch):
    """A compiler that rejects -fopenmp (Apple clang) must lead to a single thread build."""
    real = cbuild._attempts

    monkeypatch.setattr(cbuild, "_attempts", lambda s, o: [
        ["gcc", "-O3", "-fopenmp-nonexistent-flag", "-shared", "-fPIC", str(s), "-o", str(o)],
        *real(s, o)])
    out = tmp_path / "add2.so"
    cbuild.compile_library(_src(tmp_path), out)
    assert ctypes.CDLL(str(out)).add(4, 5) == 9


def test_error_names_the_fix_when_nothing_compiles(tmp_path, monkeypatch):
    monkeypatch.setattr(cbuild, "_attempts", lambda s, o: [["definitely-not-a-compiler", str(s)]])
    with pytest.raises(RuntimeError, match="could not compile"):
        cbuild.compile_library(_src(tmp_path), tmp_path / "x.so")
