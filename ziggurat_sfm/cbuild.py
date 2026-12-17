"""Compile a C source file shipped with the package and load it with ctypes.

Tries, in order, OpenMP builds with GCC (the Homebrew names gcc-15 to gcc-11 first, since on a
Mac plain `gcc` is Apple clang without OpenMP), then a plain single thread build with whatever
C compiler exists. The environment variable CC, if set, is tried first. The faster the better:
the dense stage is about twice as slow without OpenMP on two cores."""
import ctypes
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess

_loaded = {}


def _attempts(source, out):
    """Command lines to try, best first."""
    arch = [] if platform.machine().lower() in ("arm64", "aarch64") and platform.system() == "Darwin" \
        else ["-march=native"]
    tail = ["-shared", "-fPIC", str(source), "-o", str(out), "-lm"]
    names = ([os.environ["CC"]] if os.environ.get("CC") else []) + \
        [f"gcc-{v}" for v in range(15, 10, -1)] + ["gcc"]
    seen, found = set(), []
    for n in names:
        path = shutil.which(n)
        if path and path not in seen:
            seen.add(path)
            found.append(path)
    cmds = []
    for cc in found:
        cmds.append([cc, "-O3", *arch, "-ffast-math", "-fopenmp", *tail])
    for cc in found + [p for p in (shutil.which("cc"), shutil.which("clang")) if p and p not in found]:
        cmds.append([cc, "-O3", *arch, "-ffast-math", *tail])         # no OpenMP: one thread
        cmds.append([cc, "-O2", *tail])                                # last resort
    return cmds


def compile_library(source, out):
    """Builds `source` into the shared library `out`; returns the command that worked."""
    errors = []
    for cmd in _attempts(source, out):
        try:
            run = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:
            errors.append(f"{cmd[0]}: {exc}")
            continue
        if run.returncode == 0 and pathlib.Path(out).exists():
            return cmd
        errors.append(f"{' '.join(cmd[:3])}...: {run.stderr.strip().splitlines()[-1:] or run.returncode}")
    hint = ("install a C compiler: on a Mac run `xcode-select --install` and, for the faster "
            "multi thread build, `brew install gcc`") if platform.system() == "Darwin" else \
        "install gcc (for example `sudo apt install build-essential`)"
    raise RuntimeError(f"could not compile {source}; {hint}. Tried: " + " | ".join(errors))


def load(source):
    source = pathlib.Path(source)
    if source not in _loaded:
        tag = hashlib.sha1(source.read_bytes()).hexdigest()[:12]
        cache = pathlib.Path.home() / ".cache" / "ziggurat_sfm"
        cache.mkdir(parents=True, exist_ok=True)
        lib = cache / f"{source.stem}_{tag}.so"
        if not lib.exists():
            compile_library(source, lib)
        _loaded[source] = ctypes.CDLL(str(lib))
    return _loaded[source]
