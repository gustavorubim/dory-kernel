"""Create A000 once, with paired external and self comparisons on the same build."""
import datetime
import json
import os
import statistics
import sys
from pathlib import Path
from checks import build_at, headroom, identity
from lab import BUILD, CONTROL, HERE, ROOT, check, digest, exclusive, git, judge, quality, stage

NOTES = HERE / "experiments"
LEDGER = NOTES / "ledger.jsonl"
CALIBRATION = NOTES / "A0-20261231-100000.json"


def timestamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write_once(dest, data):
    with dest.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def append(data):
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def session_check():
    check(not os.getenv("DORY_PROFILE"), "Unset DORY_PROFILE for judging")
    check(not git(HERE, "status", "--porcelain"), "Use committed code only")
    ctl = json.loads(CALIBRATION.read_text())
    check(len(ctl["ratios"]) == 5 and max(abs(r-1) for r in ctl["ratios"]) <= .05,
          "Fresh clean control needed")
    check(ctl["sha256"] == digest(CONTROL / "windows/build/dory.exe"), "Uncalibrated control")
    return judge()


def paired(j, a, b):
    left, right = j.duel(a, b)
    ratios = [j.score(y, x) for x, y in zip(left, right)]
    ma, mb = j.median(left), j.median(right)
    return dict(a=left, b=right, ratios=ratios, median=statistics.median(ratios),
                wins=sum(r > 1 for r in ratios), max_deviation=max(abs(r-1) for r in ratios),
                reference=ma, candidate=mb, score=j.score(mb, j.baseline()),
                components=dict(decode=mb["decode"]/ma["decode"], prefill=mb["prefill"]/ma["prefill"],
                                memory=ma["memory"]/mb["memory"]))


def baseline():
    check(not LEDGER.exists(), "A000 is immutable")
    check(git(HERE, "branch", "--show-current") == "win-asm/parity", "Wrong baseline branch")
    j = session_check()
    meta = dict(id="A000", revision=git(HERE, "rev-parse", "HEAD"), start=timestamp(),
                source=git(HERE, "rev-parse", "HEAD:windows/asm/src"),
                build=build_at(), identity=identity(), calibration=digest(CALIBRATION),
                windows_noise=json.loads((ROOT / "windows/bench/noise.json").read_text())["noise"])
    with exclusive(j), stage() as tree:
        meta["quality"] = quality(j, tree)
        print("Quality", meta["quality"], flush=True)
        meta["headroom"] = headroom(j, tree)
        print("Full context", meta["headroom"], flush=True)
        write_once(BUILD / "A000-qualification.json", meta)
        print("Windows 055 and A000", flush=True)
        meta["external"] = paired(j, CONTROL, tree)
        write_once(BUILD / "A000-external.json", meta)
        print("A000 against itself", flush=True)
        meta["self"] = paired(j, tree, tree)
        meta["noise"] = meta["self"]["max_deviation"]
    meta["end"] = timestamp()
    meta["floor"] = max(.02, meta["windows_noise"], meta["noise"])
    meta["verdict"] = "baseline" if meta["noise"] <= .05 else "review"
    write_once(NOTES / "A000.json", meta)
    append(meta)
    print("External:", meta["external"]["candidate"], meta["external"]["score"],
          meta["external"]["median"], "Noise:", meta["noise"], meta["verdict"])
    check(meta["verdict"] == "baseline", "High noise. Pause performance for review.")


if __name__ == "__main__":
    baseline()
