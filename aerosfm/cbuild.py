"""Compile a C source file shipped with the package and load it with ctypes."""
import ctypes
import hashlib
import pathlib
import subprocess

_loaded = {}


def load(source):
    source = pathlib.Path(source)
    if source not in _loaded:
        tag = hashlib.sha1(source.read_bytes()).hexdigest()[:12]
        cache = pathlib.Path.home() / ".cache" / "aerosfm"
        cache.mkdir(parents=True, exist_ok=True)
        lib = cache / f"{source.stem}_{tag}.so"
        if not lib.exists():
            subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared",
                            "-fPIC", str(source), "-o", str(lib), "-lm"], check=True)
        _loaded[source] = ctypes.CDLL(str(lib))
    return _loaded[source]
