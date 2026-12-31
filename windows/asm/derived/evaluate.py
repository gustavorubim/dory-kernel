"""Judge recovered Windows assembly against 055, using only the pinned judge functions."""
import argparse
import contextlib
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile

from recover import HERE, BUILD, CUBIN, EXE, sections, sha
sys.path.insert(0, str(HERE.parent / "evaluation"))
from lab import CONTROL, MODEL, REV, ROOT, SEVEN, check, digest, exclusive, git, judge, quality
from baseline import paired, session_check, timestamp
from checks import engine, headroom, identity
from climb import exact
from inputs import qualify

NOTES = HERE / "experiments"
RECORD = NOTES / "ledger.jsonl"
CONTROL_EXE = CONTROL / "windows/build/dory.exe"


def records():
    if not RECORD.exists():
        return []
    return [json.loads(s) for s in RECORD.read_text().splitlines()]


def verify_055(exe):
    """Identify both timestamp fields from the PE rather than accepting arbitrary differences."""
    a, b = (bytearray(p.read_bytes()) for p in (CONTROL_EXE, exe))
    check(sha(a) == EXE, "Changed 055 executable")
    pe = struct.unpack_from("<I", a, 60)[0]
    opt = pe+24
    check(struct.unpack_from("<H", a, opt)[0] == 0x20b, "Expected PE32+")
    dbg, length = struct.unpack_from("<II", a, opt+112+8*6)
    check(length == 28, "Unexpected debug directory")
    sec = opt+struct.unpack_from("<H", a, pe+20)[0]
    for n in range(struct.unpack_from("<H", a, pe+6)[0]):
        size, rva, _, start = struct.unpack_from("<4I", a, sec+40*n+8)
        if rva <= dbg < rva+size:
            stamp = start+dbg-rva+4
            break
    for v in (a, b):
        check(v[stamp:stamp+4] == v[pe+8:pe+12], "PE timestamp mismatch")
        for p in (pe+8, stamp):
            v[p:p+4] = bytes(4)
    check(a == b, "D000 differs outside timestamps")
    return sha(a)


def build_info(folder, rebuild):
    dst = folder / "build"
    dst.mkdir(exist_ok=True)
    if rebuild:
        with (dst / "compile.log").open("wb") as log:
            subprocess.run(["cmd.exe", "/d", "/c", "build.cmd"], cwd=folder,
                           env=dict(os.environ, ASM_PYTHON=sys.executable),
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    gpu = (dst / "assembled.cubin").read_bytes()
    exe = dst / "dory.exe"
    check((dst / "linked/dory.2.sm_89.cubin").read_bytes() == gpu, "Stale linked output")
    check((dst / "assembled.fatbin").read_bytes() in sections(exe)[".nv_fatb"], "Missing fatbin")
    data = (dst / "gpu.resources").read_text()
    resources = {name: list(map(int, (regs, stack, shared))) for name, regs, stack, shared in
                 re.findall(r"Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+)", data)}
    check(len(resources) >= 12, "Missing kernels")
    for name, (regs, stack, shared) in resources.items():
        # A grid-wide wait is only safe if all 46 blocks can be resident together.
        threads = 1024 if "runILi1E" in name else 384 if "runILi8ELb0" in name else 512
        if "runILi" in name or "resume" in name:
            check(((regs+7)//8)*8*threads <= 65536 and shared <= 49152, "Unsafe occupancy "+name)
    return dict(exe=digest(exe), text=sha(sections(exe)[".text"]), cubin=sha(gpu),
                assembly=digest(dst / "assembled.ptx"), resources=resources)


@contextlib.contextmanager
def stage(folder, meta):
    with tempfile.TemporaryDirectory(prefix="staged-", dir=folder / "build") as tmp:
        tree = Path(tmp)
        win = tree / "windows"
        (win / "build").mkdir(parents=True)
        (win / "src").mkdir()
        exe, weights = win / "build/dory.exe", win / "src/guesser.bin"
        shutil.copyfile(folder / "build/dory.exe", exe)
        shutil.copyfile(CONTROL / "windows/src/guesser.bin", weights)
        check(digest(exe) == meta["exe"] and digest(weights) == SEVEN, "Wrong staged files")
        yield tree


def describe(name, rows, idea):
    base = git(HERE, "rev-parse", "HEAD")
    check(git(HERE, "branch", "--show-current") == "win-asm/055-best", "Wrong judge checkout")
    check(not git(HERE, "diff", "--name-only", REV, "HEAD", "--", "../../src", "../../build.cmd"),
          "055 host inputs changed")
    if name == "D000":
        check(not rows, "D000 already recorded")
        return HERE, dict(id=name, revision=base, idea="Reassembled 055", start=timestamp())
    m = re.fullmatch(r"(D\d{3})-[a-z0-9-]+", name)
    check(m and m[1] != "D000" and rows and rows[0]["verdict"] == "baseline", "No valid D000")
    folder = ROOT / ("worktrees/win-asm-"+name) / "windows/asm/derived"
    check(git(folder, "branch", "--show-current") == "win-asm/"+name, "Wrong branch")
    check(not git(folder, "status", "--porcelain"), "Dirty candidate")
    rev = git(folder, "rev-parse", "HEAD")
    check(git(folder, "merge-base", base, rev) == base, "Stale parent")
    attempts = [r for r in rows if r["id"] == m[1]]
    note = f"windows/asm/derived/experiments/{name}.md"
    # The records branch advances between attempts. Inspect the prediction's
    # own parent, then check the complete candidate against today's best.
    since = attempts[-1]["revision"] if attempts else base
    if attempts:
        check(git(folder, "merge-base", since, rev) == since, "Lost earlier attempt")
    edits = git(folder, "rev-list", "--reverse", "--no-merges", rev, "^"+base, "^"+since)
    check(len(edits.splitlines()) >= 2, "Separate prediction and implementation required")
    first = edits.splitlines()[0]
    check(git(folder, "diff", "--name-only", first+"^", first) == note, "Predict first")
    changed = git(folder, "diff", "--no-renames", "--name-only", base, rev).splitlines()
    check(note in changed and len(changed) > 1, "Missing note or implementation")
    for path in changed:
        check(path == note or path.startswith("windows/asm/derived/src/"), "Out of scope "+path)
    check(len(attempts) < 3 and all(r["name"] == name and r["verdict"] != "merge"
          and r["revision"] != rev for r in attempts) and m[1] >= max(r["id"] for r in rows),
          "Reused number, closed experiment or repeated attempt")
    lines = git(folder, "diff", "--numstat", base, rev, "--", "src").splitlines()
    delta = sum(int(x.split()[0])-int(x.split()[1]) for x in lines)
    return folder, dict(id=m[1], name=name, idea=idea, base=base, revision=rev, start=timestamp(),
                        attempt=len(attempts)+1, net_lines=delta, policy=2,
                        floor=max(.01, 2*rows[0]["noise"]), noise=rows[0]["noise"])


def decide(j, r, best, trial):
    d = r["duel"]
    wins = j.CFG["merge"]["min_wins"]
    gate = 1-j.CFG["gates"]["max_regression"]
    enough = min(d["components"].values()) >= gate
    consistent = d["wins"] >= wins
    speed = consistent and d["median"] >= 1+r["floor"]
    if enough and consistent and not speed and d["median"] > 1+r["noise"]:
        print("Repeat smaller gain, trial starts first", flush=True)
        reversed_pair = paired(j, trial, best)
        # Express all ratios as trial divided by incumbent after reversing the order.
        ratios = [j.score(x, y) for x, y in zip(reversed_pair["a"], reversed_pair["b"])]
        comps = {k: 1/v for k, v in reversed_pair["components"].items()}
        repeat = dict(trial=reversed_pair["a"], incumbent=reversed_pair["b"],
                      ratios=ratios, components=comps, median=statistics.median(ratios),
                      wins=sum(x > 1 for x in ratios))
        r["confirmation"] = repeat
        enough &= min(comps.values()) >= gate
        speed = repeat["wins"] >= wins and repeat["median"] > 1+r["noise"]
        print("Confirmed trial/incumbent", repeat["median"], repeat["wins"], flush=True)
    simpler = r["net_lines"] < 0 and d["median"] >= j.CFG["merge"]["simplify_ratio"]
    if not enough:
        return "reject", "component regression"
    if speed:
        return "merge", "confirmed speed" if "confirmation" in r else "speed"
    if simpler:
        return "merge", "simplification"
    return "reject", "insufficient evidence"


def run(name, idea, confirm=""):
    j = session_check()
    qualify(ROOT, MODEL)
    rows = records()
    folder, r = describe(name, rows, idea)
    initial = name == "D000"
    if confirm:
        previous = next(v for v in rows if v["revision"] == confirm)
        check(not git(folder, "diff", "--name-only", confirm, "HEAD", "--", "src"),
              "Confirmation must exactly match frozen source")
        r["confirmed_source"] = confirm
    check(sha(CONTROL_EXE.read_bytes()) == EXE, "Control changed")
    if initial:
        r["identity"] = identity()
        r["build"] = build_info(HERE, True)
        r["normalized_pe"] = verify_055(BUILD / "dory.exe")
        check(r["build"]["cubin"] == CUBIN, "Recovered GPU module differs")
        print("055 host and GPU identical except timestamps", flush=True)
    with exclusive(j):
        try:
            if not initial:
                r["incumbent"] = build_info(HERE, True)
                r["build"] = build_info(folder, True)
                if confirm:
                    check(r["build"]["cubin"] == previous["build"]["cubin"] and
                          r["build"]["text"] == previous["build"]["text"],
                          "Confirmation differs from the prior CPU or GPU code")
                print("Native image changed", r["build"]["cubin"] != r["incumbent"]["cubin"], flush=True)
            with stage(folder, r["build"]) as trial, contextlib.ExitStack() as stack:
                best = CONTROL if initial else stack.enter_context(stage(HERE, r["incumbent"]))
                r["quality"] = quality(j, trial)
                print(r["quality"], flush=True)
                r["greedy"] = exact(j, trial)
                r["headroom"] = headroom(j, trial)
                print(r["greedy"], "greedy + full context", r["headroom"], flush=True)
                r["duel"] = d = paired(j, best, trial)
                check(git(folder, "rev-parse", "HEAD") == r["revision"] and
                      not git(folder, "status", "--porcelain"), "Source changed during trial")
                if initial:
                    r["noise"] = d["max_deviation"]
                    windows = json.loads((ROOT / "windows/bench/noise.json").read_text())["noise"]
                    r["floor"] = max(windows, r["noise"], j.CFG["merge"]["min_gain"])
                    r["verdict"] = "baseline" if r["noise"] <= .05 else "review"
                else:
                    r["vs_055"] = d["score"]/j.score(rows[0]["duel"]["reference"], j.baseline())
                    r["verdict"], r["reason"] = decide(j, r, best, trial)
                print(d["candidate"], d["score"], d["median"], d["wins"], r.get("noise"), flush=True)
        except Exception as exc:
            r.update(verdict="invalid", error=str(exc))
            raise
        finally:
            r.setdefault("verdict", "invalid")
            r["end"] = timestamp()
            with RECORD.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
            print(r["id"], r["verdict"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--idea", default="")
    parser.add_argument("--confirm", default="")
    args = parser.parse_args()
    run(args.name, args.idea, args.confirm)
