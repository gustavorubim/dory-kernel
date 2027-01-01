"""Local, sequential Windows study. All generated files stay out of git."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess as sp
import time

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
ROOT = WT.parents[1] if WT.parent.name == "worktrees" else WT
BUILD = ROOT / "build"
LAB = BUILD / "agent-draft-20270101"
ARENA = BUILD / "attention/arena"
BASE = ARENA / "runs/again2"
INIT = BUILD / "train/arena/all512.init"
RUNS = LAB / "runs"
# Extended by the owner on 1 January through 08:00 Eastern on 2 January 2027.
DEADLINE = datetime.datetime(2027, 1, 2, 13, 0, tzinfo=datetime.timezone.utc).timestamp()
SOURCES = [BUILD / "batch/data", BUILD / "batch4/big0", BUILD / "batch4/big1",
           *(BUILD / f"real/real{i}" for i in range(6))]


def remaining():
    return int(DEADLINE - time.time()) - 60


def preflight(minimum=30, need=6600):
    if remaining() < minimum:
        raise RuntimeError("out of time for this phase")
    status = sp.check_output(["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.free",
                              "--format=csv,noheader,nounits"], text=True).strip()
    print(datetime.datetime.now().isoformat(), status, flush=True)
    card, temp, busy, free = status.split(",")
    if "4070" not in card or float(temp) >= 60 or float(busy) > 15 or int(free) < need:
        raise RuntimeError("GPU not ready")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def trainer(variant="trainer", transform=None):
    directory = LAB / variant
    directory.mkdir(parents=True, exist_ok=True)
    src = sp.check_output(["git", "show", "0c87b2b:windows/drafter/src/train.cu"], cwd=ROOT).decode()
    anchor = '    load();\n    printf("texts that decided'
    assert src.count(anchor) == 1
    src = src.replace(anchor, '    save();  // Always export the final step for the paired experiment.\n' + anchor)
    cmd = (ARENA / "bin/512_7_4_8_8/build.cmd").read_text()
    assert cmd.count(r"..\train_512_7_4_8_8.exe") == 1
    cmd = cmd.replace(r"..\train_512_7_4_8_8.exe", "study.exe")
    if transform:
        src = transform(src)
    (directory / "train.cu").write_text(src, encoding="utf-8")
    (directory / "build.cmd").write_text(cmd, encoding="utf-8")
    sp.run(["cmd.exe", "/d", "/c", "build.cmd"], cwd=directory, check=True, timeout=150)


def train(arm, seed, extra=(), base=BASE, init=INIT, variant="trainer", steps=10000, options=()):
    preflight(1750 if steps >= 10000 else 180)
    RUNS.mkdir(exist_ok=True, parents=True)
    out = RUNS / f"{arm}{seed}"
    if any(out.parent.glob(out.name + ".*")):
        raise FileExistsError(out)
    exe = LAB / variant / "study.exe"
    args = [str(exe), "--data", ",".join(p.as_posix() for p in [*SOURCES, *extra]),
            "--init", str(init), "--out", str(out), "--attention", "1", "--cosine", "1",
            "--seconds", "3200", "--exam", str(BUILD / "real/exam"), "--steps", str(steps),
            "--every", str(min(500, steps)), "--layers", "2", "--rate", "0.0005", "--tv", "0.8",
            "--drop_in", "0", "--seed", str(seed), "--from", str(base), "--policy", "1", *options]
    meta = dict(args=args, sha256={str(p): digest(p) for p in [exe, base.with_suffix(".net"), init]})
    out.with_suffix(".config.json").write_text(json.dumps(meta, indent=2))
    with out.with_suffix(".log").open("x") as f:
        sp.run(args, stdout=f, stderr=sp.STDOUT, check=True, timeout=min(3400, remaining()))
    print(out, digest(out.with_suffix(".net")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "A"])
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "build":
        trainer()
    else:
        train(args.stage, args.seed)
