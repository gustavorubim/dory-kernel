"""Rebuild 055 with one of the two local CUDA transfer patches."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import (BUILD, CONTROL, CONTROL_EXE, EXE, HERE, MODEL, ROOT, REV, SEVEN, check,
                      digest, exact, exclusive, git, headroom, paired, quality, session_check, timestamp)
from baseline import write_once
from inputs import qualify
from verify_raw import verify

PORT = HERE / "port"
parser = argparse.ArgumentParser()
parser.add_argument("version", choices=("P001", "P002"))
parser.add_argument("--inspect", action="store_true")
args = parser.parse_args()
TRIAL = BUILD / args.version
WIN = TRIAL / "windows"
EXE_PATH = WIN / "build/dory.exe"
PATCH = PORT / ("D003-D005.patch" if args.version == "P001" else "D003-aligned.patch")


def prepare():
    check(git(HERE, "branch", "--show-current") == "win-asm/port-055", "Wrong study branch")
    check(git(CONTROL, "rev-parse", "HEAD") == REV, "Wrong 055")
    check(not git(CONTROL, "status", "--porcelain") and digest(CONTROL_EXE) == EXE, "Dirty 055")
    (WIN / "src").mkdir(parents=True, exist_ok=True)
    for rel in ("build.cmd", "src/guesser.bin", "src/kernels.cu", "src/dory.cpp", "src/shared.h", "src/json.h"):
        shutil.copyfile(CONTROL / "windows" / rel, WIN / rel)
    root = HERE.parents[2]
    subprocess.run(["git", "apply", "--whitespace=error", "--directory="+WIN.relative_to(root).as_posix(),
                    PATCH], check=True, cwd=root)
    check(digest(WIN / "src/kernels.cu") != digest(CONTROL / "windows/src/kernels.cu"), "Patch not applied")
    env = dict(os.environ, TEMP=str(TRIAL), TMP=str(TRIAL))
    with (TRIAL / "build.log").open("wb") as log:
        subprocess.run(["cmd.exe", "/d", "/c", "build.cmd"], cwd=WIN, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=180)
    obj = Path(os.environ["CUDA_PATH"]) / "bin/cuobjdump.exe"
    for opt in ("sass", "res-usage"):
        with (TRIAL / opt).open("wb") as out:
            subprocess.run([obj, "-"+opt, EXE_PATH], stdout=out, check=True)
    record = dict(source=digest(WIN / "src/kernels.cu"), patch=digest(PATCH), exe=digest(EXE_PATH),
                  control=EXE, weights=digest(WIN / "src/guesser.bin"), loads={}, resources={})
    check(record["weights"] == SEVEN, "Wrong guesser")
    for body in (TRIAL / "sass").read_text().split("Function : ")[1:]:
        name = body.splitlines()[0].strip()
        record["loads"][name] = [body.count(k) for k in ("LDG.E.NA", "LD.E.128", "LD.E.64", "STL.", "LDL.")]
    for name, regs, stack, shared in re.findall(r"Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+)",
                                               (TRIAL / "res-usage").read_text()):
        regs, stack, shared = map(int, (regs, stack, shared))
        record["resources"][name] = [regs, stack, shared]
        if "runILi" in name or "resume" in name:
            threads = 1024 if "runILi1E" in name else 384 if "runILi8ELb0" in name else 512
            check(((regs+7)//8)*8*threads <= 65536 and shared <= 49152, "Unsafe occupancy "+name)
    check(len(record["resources"]) >= 12 and len(record["loads"]) >= 12, "Missing function data")
    print("Hint, wide load, split load, local stores and loads", flush=True)
    for name, counts in record["loads"].items():
        if counts[0] or "256ELb0" in name:
            print(name[:37], counts, flush=True)
    return record


def study():
    j = session_check()
    qualify(ROOT, MODEL)
    dest = PORT / ("result.json" if args.version == "P001" else "result-P002.json")
    check(not dest.exists(), "Study already recorded")
    data = dict(revision=git(HERE, "rev-parse", "HEAD"), start=timestamp(), build=prepare())
    with exclusive(j):
        try:
            data["quality"] = quality(j, TRIAL)
            data["greedy"] = exact(j, TRIAL)
            data["headroom"] = headroom(j, TRIAL)
            data["raw"] = verify(j, TRIAL)
            check(not any(v["different_bits"] for v in data["raw"].values()), "Raw mismatch")
            print("All correctness checks passed", flush=True)
            check(digest(EXE_PATH) == data["build"]["exe"], "Changed binary")
            data["comparison"] = pair = paired(j, CONTROL, TRIAL)
            print(pair["reference"], pair["candidate"], pair["median"], pair["wins"], flush=True)
            check(git(HERE, "rev-parse", "HEAD") == data["revision"] and not git(HERE, "status", "--porcelain"),
                  "Study changed")
        except Exception as exc:
            data["error"] = str(exc)
            raise
        finally:
            data["end"] = timestamp()
            write_once(dest, data)


if __name__ == "__main__":
    if args.inspect:
        prepare()
    else:
        study()
