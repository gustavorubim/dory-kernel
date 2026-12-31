"""Local parity lab. Run with python -B and the cached NumPy installation."""
import argparse
import contextlib
import ctypes
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import tempfile
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
# The research worktrees share the primary checkout's model and frozen control.
# When running the accepted export on main, windows/asm is already in that checkout.
CHECKOUT = HERE.parents[1]
ROOT = (CHECKOUT.parents[1] if CHECKOUT.parent.name == "worktrees"
        and (CHECKOUT / ".git").is_file() else CHECKOUT)
CONTROL = ROOT / "worktrees/win-asm-control"
BUILD = HERE / "build"
REV = "1022f2125dbb58931cb9a438278eeb9f5e541c6c"
SEVEN = "e52f2ad260de0cdae0a2a26d57bf4d5aa15209c4eed95949cd1cf866c881c834"
RULES = {
    "windows/bench": "e8f80693d3aa2743e9d452a6452b7c26ab63e317",
    "bench/prompts.json": "c66866bf26002bd76c57150e24f39980073a9a9f",
}
MODEL = ROOT / "models/Dory2.0-4B-NVFP4"


def git(tree, *args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=tree, text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, why):
    if not condition:
        raise RuntimeError(why)


def judge():
    check(git(ROOT, "branch", "--show-current") == "main", "Root must remain on main")
    for path, expected in RULES.items():
        check(git(ROOT, "rev-parse", "HEAD:" + path) == expected, f"Changed rule {path}")
    check(not git(ROOT, "status", "--porcelain", "--", *RULES, "windows/src", "windows/build.cmd",
                  "windows/experiments/ledger.jsonl"), "Dirty reference or rules")
    check(git(CONTROL, "rev-parse", "HEAD") == REV, "Unexpected control revision")
    check(not git(CONTROL, "status", "--porcelain"), "Dirty control")
    check(digest(CONTROL / "windows/src/guesser.bin") == SEVEN, "Changed seven_all")
    check(digest(HERE.parent / "src/guesser.bin") == SEVEN, "Assembly weights differ")
    spec = importlib.util.spec_from_file_location("frozen_windows_judge", ROOT / "windows/bench/run.py")
    j = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(j)
    check(j.baseline() == dict(decode=64.15321462389373, prefill=1717.5903356630458,
                               memory=5.130960896), "Changed baseline")
    return j


@contextlib.contextmanager
def exclusive(j):
    # Covers this series only. Check the rest of the board separately.
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = ctypes.c_void_p
    k.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
    k.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = k.CreateMutexW(None, False, r"Local\DoryWindowsAsmLab")
    err = ctypes.get_last_error()
    check(handle and err != 183, "Another assembly GPU session is active")
    try:
        j.preflight()
        temp, free = j.gpu("temperature.gpu", "memory.free")
        check(free >= 7000, f"Only {free} MiB free. Leave room for the desktop")
        j.cool_down()
        check(j.gpu("temperature.gpu")[0] < j.CFG["start_below_celsius"], "GPU still hot")
        yield
    finally:
        k.CloseHandle(handle)


ENGINE_FILES = ("dory.exe", "pipeline.cubin", "prepare.cubin")


@contextlib.contextmanager
def stage(build=BUILD):
    """Adapt the directory layout only. Keep the trusted Engine class untouched."""
    with tempfile.TemporaryDirectory(prefix="stage-", dir=build) as folder:
        tree = Path(folder)
        dest = tree / "windows/build"
        dest.mkdir(parents=True)
        for name in ENGINE_FILES:
            shutil.copyfile(build / name, dest / name)
            check(digest(build / name) == digest(dest / name), name)
        (tree / "src").mkdir()
        weights = tree / "src/guesser.bin"
        shutil.copyfile(HERE.parent / "src/guesser.bin", weights)
        check(digest(weights) == SEVEN, "Incorrect staged weights")
        yield tree


def quality(j, tree):
    q, g = j.quality(tree), j.CFG["gates"]
    check(q["kl"] <= g["kl"] and q["top1"] >= g["top1"] and q["token_gap"] <= g["token_gap"],
          f"Quality failure {q}")
    return q


def calibrate(j):
    start = datetime.datetime.now().isoformat(timespec="seconds")
    path = CONTROL / "windows/build/dory.exe"
    check(path.exists(), "Build Windows 055 in its detached worktree first")
    data = dict(start=start, control=REV, sha256=digest(path), weights=SEVEN)
    with exclusive(j):
        data["quality"] = quality(j, CONTROL)
        print(data["quality"], flush=True)
        a, b = j.duel(CONTROL, CONTROL)
    ratios = [j.score(y, x) for x, y in zip(a, b)]
    data.update(a=a, b=b, ratios=ratios, median=statistics.median(ratios),
                noise=max(abs(r - 1) for r in ratios))
    BUILD.mkdir(exist_ok=True)
    dest = BUILD / ("control-" + start.replace(":", "") + ".json")
    with dest.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(dest, data["median"], data["noise"])
    check(data["noise"] <= 0.05, "High control noise. Stop for review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("control", "check"))
    args = parser.parse_args()
    j = judge()
    if args.action == "control":
        calibrate(j)
    else:
        print("055, seven_all, baseline, prompts and Windows rules verified")
