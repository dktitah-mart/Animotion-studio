"""S1 (0.59): the pure-NumPy modules import without Blender, fast, and importing writes nothing.

    python tests/test_s1_headless.py        (or pytest tests/test_s1_headless.py)

Each import runs in a fresh interpreter with bpy blocked (sys.modules["bpy"] = None), so it holds the
same inside Blender's own Python. Times are the best of three warm runs (the first run compiles .pyc).
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(REPO, "cultures_anim_pack", "scripts")


def _timed(code, runs=3):
    prog = ("import sys, time\nsys.modules['bpy'] = None\nsys.path.insert(0, %r)\nsys.path.insert(0, %r)\n"
            "import numpy\nt = time.perf_counter()\n%s\nprint(time.perf_counter() - t)\n") % (REPO, CK, code)
    best = None
    for _ in range(runs + 1):
        out = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, cwd=REPO)
        assert out.returncode == 0, out.stderr[-2000:]
        t = float(out.stdout.strip().splitlines()[-1])
        best = t if best is None else min(best, t)
    return best


def _numpy_s():
    prog = "import time\nt = time.perf_counter()\nimport numpy\nprint(time.perf_counter() - t)\n"
    return min(float(subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True).stdout)
               for _ in range(3))


def _status():
    return subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=REPO).stdout


def test_pure_modules_without_bpy():
    # numpy itself is not counted: the budget is for cascadeur_lite (numpy is imported first)
    t = _timed("from cascadeur_lite import gamepack, poses, fallfix, paired, mount\n"
               "import cascadeur_lite\nassert cascadeur_lite.HAS_BPY is False")
    assert t < 0.10, f"cascadeur_lite import {t:.3f} s"


def test_culture_kit_fast_and_clean():
    before = _status()
    t = _timed("import culture_kit")
    assert t < 0.15, f"culture_kit import {t:.3f} s"
    assert _status() == before, "importing culture_kit changed files:\n" + _status()


BUILDERS = ["build_hastatus_" + n for n in ("relaxed", "draw", "pila", "charge", "strikes", "fatigue", "exchanges",
                                             "deaths", "hits")] + \
    ["stance_variants", "long_strikes"] + \
    ["build_" + n for n in ("archer", "gaul", "hoplite", "iberian", "libyan", "slinger")]


def test_builders_import_clean():
    """The NumPy builders (the Blender ones, combat/march/march_draw/export/render, still need bpy). 0.59: no builder solves poses or writes files on import (build_hastatus_pila took 40 s and wrote
    pila_aim.json, build_hastatus_relaxed wrote relaxed_pila.json)."""
    before = _status()
    code = "sys.path.insert(0, %r)\n" % os.path.join(REPO, "hastatus_anim_pack", "scripts") + \
        "".join("import %s\n" % m for m in BUILDERS)
    t = _timed(code, runs=1)
    assert t < 2.0, f"all builders import in {t:.2f} s"
    assert _status() == before, "importing the builders changed files:\n" + _status()


if __name__ == "__main__":
    for f in (test_pure_modules_without_bpy, test_culture_kit_fast_and_clean, test_builders_import_clean):
        f()
        print("ok", f.__name__)
    print("numpy alone %.3f s (not counted)" % _numpy_s())
