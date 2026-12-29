# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""The judge. Rules are in SPEC.md sections 3 to 5. Only the owner edits this file.

  uv run bench/run.py baseline                  measure llama.cpp and record it as score 1.0
  uv run bench/run.py noise                     main against itself: how big is a fake win?
  uv run bench/run.py judge 012-slug --idea "…" experiment branch against main
  uv run bench/run.py holdout                   main on prompts the loop never optimises for

--dry-run skips the power and heat checks, writes nothing, and can never say "merge".
"""
import argparse, ctypes, datetime, glob, hashlib, json, mmap, os, re, statistics, subprocess, sys, tempfile, time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "bench/config.json").read_text())
LEDGER = ROOT / "mac/experiments/ledger.jsonl"
GOLDEN = ROOT / "bench/golden"
VOCAB = 131072


# ---------- the machine ----------

def out(*cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def heat():
    return int(out("notifyutil", "-g", "com.apple.system.thermalpressurelevel").split()[-1])


def on_battery():
    return "AC Power" not in out("pmset", "-g", "batt")


def preflight(allow_battery):
    problems = []
    if on_battery() and not allow_battery:
        problems.append("running on battery: plug in the charger, or pass --battery")
    if re.search(r"lowpowermode\s+1", out("pmset", "-g")):
        problems.append("Low Power Mode is on")
    if heat() > 0:
        problems.append("the machine is already hot: let it cool")
    if problems:
        sys.exit("Not measuring:\n- " + "\n- ".join(problems))


def cool_down():
    for _ in range(60):
        if heat() == 0:
            break
        time.sleep(5)
    time.sleep(CFG["rest_seconds"])


# ---------- memory, seen from outside the process ----------

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
for f in (libc.munmap, libc.msync, libc.mincore):
    f.argtypes = [ctypes.c_void_p, ctypes.c_size_t] + ([] if f is libc.munmap else
                  [ctypes.c_int] if f is libc.msync else [ctypes.c_void_p])
MS_INVALIDATE = 2


def model_files():
    return [p for p in glob.glob(str(ROOT / "models/**/*"), recursive=True)
            if os.path.isfile(p) and os.path.getsize(p) > 1 << 20]


def mapped(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
    if addr in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), f"mmap failed: {path}")
    return addr, size


def file_bytes_in_ram(evict=False):
    total = 0
    for path in model_files():
        addr, size = mapped(path)
        if evict:
            libc.msync(addr, size, MS_INVALIDATE)
        pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        flags = (ctypes.c_ubyte * pages)()
        if libc.mincore(addr, size, flags) != 0:
            raise OSError(ctypes.get_errno(), "mincore failed")
        total += int((np.frombuffer(flags, np.uint8) & 1).sum()) * mmap.PAGESIZE
        libc.munmap(addr, size)
    return total


def peak_footprint(pid):
    """ri_lifetime_max_phys_footprint from proc_pid_rusage, flavour 4 (sys/resource.h)."""
    buf = (ctypes.c_uint64 * 64)()
    if libc.proc_pid_rusage(pid, 4, buf) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return buf[2 + 28]  # 16-byte uuid, then the 29th counter


# ---------- the two engines ----------

class Engine:
    """Our engine. The contract is SPEC.md section 7."""

    def __init__(self, tree):
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        self.p = subprocess.Popen(
            [str(Path(tree) / "mac/build/dory"), "--model", str(ROOT / CFG["model"]),
             "--loops", str(CFG["loops"]), "--ctx", str(CFG["ctx"])],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.read()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine stopped; see {self.log.name}")
        return json.loads(line)

    def ask(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()

    def generate(self, prompt, n):
        t0 = time.perf_counter()
        self.ask(op="generate", prompt=prompt, n=n)
        toks, times = [], []
        while "done" not in (msg := self.read()):
            times.append(time.perf_counter())
            toks.append(msg["token"])
        return toks, t0, times

    def logits(self, prompt, positions):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "logits.f32"
            self.ask(op="logits", prompt=prompt, positions=positions, out=str(path))
            self.read()
            return np.fromfile(path, "<f4").reshape(len(positions), VOCAB)

    def close(self):
        self.p.kill()
        self.p.wait()


class LlamaCpp:
    """The baseline, with the flags NVIDIA documents for Apple Silicon."""

    def __init__(self, _=None):
        b = CFG["baseline"]
        self.url = f"http://127.0.0.1:{b['port']}"
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        self.p = subprocess.Popen(
            [str(ROOT / b["server"]), "-m", str(ROOT / b["gguf"]), "--port", str(b["port"]), *b["flags"]],
            cwd=ROOT, stdout=self.log, stderr=self.log)
        for _ in range(600):
            if self.p.poll() is not None:
                break
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1)
                return
            except OSError:
                time.sleep(0.2)
        self.close()
        raise RuntimeError(f"llama-server did not start; see {self.log.name}")

    def generate(self, prompt, n):
        body = dict(prompt=prompt, n_predict=n, temperature=0, ignore_eos=True, cache_prompt=False,
                    stream=True, return_tokens=True)
        req = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        toks, times, t0 = [], [], time.perf_counter()
        with urllib.request.urlopen(req) as r:
            for line in r:
                if line.startswith(b"data: "):
                    msg = json.loads(line[6:])
                    if msg.get("stop"):
                        break
                    new = msg.get("tokens", [])
                    toks += new
                    times += [time.perf_counter()] * len(new)
        return toks, t0, times

    def close(self):
        self.p.kill()
        self.p.wait()


# ---------- measuring ----------

def prompts():
    return json.loads((ROOT / "bench/prompts.json").read_text())


def speed_run(make, tree, which):
    """One fresh process over every prompt. Token rates are pooled, so long prompts count for more."""
    file_bytes_in_ram(evict=True)
    e = make(tree)
    try:
        e.generate(prompts()["warmup"], 8)
        n = CFG["generate_tokens"]
        in_tok = in_sec = out_tok = out_sec = 0
        for p in prompts()[which]:
            toks, t0, times = e.generate(p["ids"], n)
            if len(toks) != n:
                raise RuntimeError(f"asked for {n} tokens, got {len(toks)}")
            in_tok, in_sec = in_tok + len(p["ids"]), in_sec + times[0] - t0
            out_tok, out_sec = out_tok + n - 1, out_sec + times[-1] - times[0]
        mem = peak_footprint(e.p.pid) + file_bytes_in_ram()
    finally:
        e.close()
    return dict(decode=out_tok / out_sec, prefill=in_tok / in_sec, memory=mem / 1e9)


def score(m, ref):
    w = CFG["weights"]
    return ((m["decode"] / ref["decode"]) ** w["decode"] * (m["prefill"] / ref["prefill"]) ** w["prefill"]
            * (ref["memory"] / m["memory"]) ** w["memory"])


def median(runs):
    return {k: statistics.median(r[k] for r in runs) for k in runs[0]}


def duel(a_tree, b_tree):
    """Best (a) and candidate (b), back to back, swapping who goes first each round."""
    a, b = [], []
    for i in range(CFG["rounds"]):
        for tree, runs in ([(a_tree, a), (b_tree, b)] if i % 2 == 0 else [(b_tree, b), (a_tree, a)]):
            cool_down()
            runs.append(speed_run(Engine, tree, "speed"))
        print(f"  round {i + 1}: best {a[-1]['decode']:.2f} tok/s, candidate {b[-1]['decode']:.2f} tok/s, "
              f"score ratio {score(b[-1], a[-1]):.3f}", flush=True)
    return a, b


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def golden():
    path, digest = GOLDEN / "logits.f32", GOLDEN / "logits.sha256"
    if not path.exists() or not digest.exists():
        sys.exit("No golden logits yet. Milestone M0 creates them with tools/reference.py.")
    if hashlib.file_digest(open(path, "rb"), "sha256").hexdigest() != digest.read_text().split()[0]:
        sys.exit("Golden logits do not match their recorded checksum.")
    return np.memmap(path, "<f4", "r").reshape(-1, VOCAB)


def quality(tree):
    ref, e, kl, same, row = golden(), Engine(tree), [], [], 0
    try:
        for p in prompts()["quality"]:
            pos = list(range(0, len(p["ids"]), CFG["quality_stride"]))
            got = log_softmax(e.logits(p["ids"], pos))
            want = log_softmax(ref[row:row + len(pos)])
            row += len(pos)
            kl += list((np.exp(want) * (want - got)).sum(-1))
            same += list(want.argmax(-1) == got.argmax(-1))
        gap = 0.0
        for p in prompts()["speed"][:2]:
            toks, _, _ = e.generate(p["ids"], CFG["generate_tokens"])
            start = len(p["ids"]) - 1
            lp = log_softmax(e.logits(p["ids"] + toks[:-1], list(range(start, start + len(toks)))))
            gap = max(gap, float((lp.max(-1) - lp[np.arange(len(toks)), toks]).max()))
    finally:
        e.close()
    return dict(kl=float(np.mean(kl)), top1=float(np.mean(same)), token_gap=gap)


# ---------- the ledger ----------

def rows():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def baseline():
    found = [r for r in rows() if r["kind"] == "baseline"]
    if not found:
        sys.exit("No baseline yet. Run: uv run bench/run.py baseline")
    return found[-1]["metrics"]


def record(dry, **row):
    row = dict(date=datetime.datetime.now().isoformat(timespec="seconds"), **row)
    if on_battery():
        row["power"] = "battery"
    print(json.dumps(row, indent=2))
    if dry:
        print("\nDry run: nothing recorded.")
        return
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def build(tree):
    r = subprocess.run(["make", "-j8"], cwd=Path(tree) / "mac", capture_output=True, text=True)
    return None if r.returncode == 0 else r.stderr[-1500:]


def main_must_be_clean():
    if out("git", "branch", "--show-current") != "main":
        sys.exit("The project root must be on main.")
    if out("git", "status", "--porcelain", "--", "mac/src", "mac/Makefile", "bench", "SPEC.md", "AGENTS.md"):
        sys.exit("main has uncommitted changes to the engine or the rules. Commit them first.")


# ---------- commands ----------

def cmd_baseline(a):
    runs = []
    for i in range(CFG["rounds"]):
        cool_down()
        runs.append(speed_run(LlamaCpp, None, "speed"))
        print(f"  round {i + 1}: {runs[-1]}", flush=True)
    record(a.dry_run, id="000", slug="llama.cpp", kind="baseline", idea=CFG["baseline"]["name"],
           metrics=median(runs), score=1.0, verdict="baseline", reason="the number to beat")


def cmd_noise(a):
    main_must_be_clean()
    if err := build(ROOT):
        sys.exit(err)
    x, y = duel(ROOT, ROOT)
    ratios = [score(q, p) for p, q in zip(x, y)]
    noise = max(abs(r - 1) for r in ratios)
    print(f"Largest fake win or loss between identical engines: {noise:.1%}")
    if not a.dry_run:
        (ROOT / "bench/noise.json").write_text(json.dumps(dict(
            noise=noise, ratios=ratios, date=datetime.datetime.now().isoformat(timespec="seconds"))) + "\n")


def cmd_holdout(a):
    main_must_be_clean()
    if err := build(ROOT):
        sys.exit(err)
    for which in ("speed", "holdout"):
        for name, make in (("llama.cpp", LlamaCpp), ("ours", Engine)):
            cool_down()
            print(f"{which:8s}{name:10s}", speed_run(make, ROOT, which), flush=True)


def cmd_judge(a):
    main_must_be_clean()
    if not re.fullmatch(r"\d{3}-[a-z0-9-]+", a.exp):
        sys.exit("Name experiments like 012-fp8-gemv.")
    num, tree, branch, base = a.exp[:3], ROOT / "worktrees" / a.exp, f"exp/{a.exp}", baseline()
    history = rows()
    if any(r["id"] == num and r["slug"] != a.exp[4:] for r in history):
        sys.exit(f"Number {num} is already used.")
    attempt = 1 + sum(r["id"] == num for r in history)
    if attempt > CFG["max_attempts"]:
        sys.exit(f"{a.exp} has used its {CFG['max_attempts']} attempts.")
    if out("git", "status", "--porcelain", cwd=tree):
        sys.exit("The worktree has uncommitted changes. Commit so the result can be reproduced.")
    note = f"mac/experiments/{a.exp}.md"
    if not (tree / note).exists():
        sys.exit(f"Write the prediction in {note} first.")

    fork = out("git", "merge-base", "main", branch)
    if out("git", "diff", "--name-only", fork, "main", "--", "mac/src", "mac/Makefile"):
        sys.exit("main has a newer engine than this branch started from. Merge main into the branch, then judge.")

    row = dict(id=num, slug=a.exp[4:], kind="experiment", attempt=attempt, idea=a.idea, branch=branch,
               commit=out("git", "rev-parse", "--short", "HEAD", cwd=tree),
               parent=out("git", "rev-parse", "--short", "main"))

    def invalid(reason, **extra):
        record(a.dry_run, **row, **extra, verdict="invalid", reason=reason)
        sys.exit(1)

    changed = out("git", "diff", "--name-only", f"main...{branch}").splitlines()
    if bad := [f for f in changed if not (f.startswith("mac/src/") or f in ("mac/Makefile", note))]:
        invalid(f"touches files outside the engine: {', '.join(bad)}")
    if err := build(tree):
        invalid(f"does not build: {err[-300:]}")

    try:
        q = quality(tree)
        g = CFG["gates"]
        fails = [f"{k} {q[k]:.4g}, limit {g[k]}" for k in ("kl", "token_gap") if not q[k] <= g[k]]
        fails += [f"top-1 {q['top1']:.1%}, needs {g['top1']:.0%}"] if not q["top1"] >= g["top1"] else []
        if fails:
            invalid("different answers: " + "; ".join(fails), quality=q)

        # The first engine has nothing to duel, so passing the gates is enough.
        first = not any(r["verdict"] == "merge" for r in history)
        if first:
            runs = []
            for _ in range(CFG["rounds"]):
                cool_down()
                runs.append(speed_run(Engine, tree, "speed"))
            m = median(runs)
            verdict, reason, extra = "merge", "first engine to pass every gate", {}
        else:
            if err := build(ROOT):
                sys.exit(f"main does not build: {err}")
            best, cand = duel(ROOT, tree)
            m, b = median(cand), median(best)
            ratios = [score(y, x) for x, y in zip(best, cand)]
            ratio, wins = statistics.median(ratios), sum(r > 1 for r in ratios)
            noise_file = ROOT / "bench/noise.json"
            noise = json.loads(noise_file.read_text())["noise"] if noise_file.exists() else 0
            need = 1 + max(CFG["merge"]["min_gain"], noise)
            worst = min(m["decode"] / b["decode"], m["prefill"] / b["prefill"], b["memory"] / m["memory"])
            stat = out("git", "diff", "--shortstat", f"main...{branch}", "--", "mac/src", "mac/Makefile")
            count = lambda word: int((re.search(rf"(\d+) {word}", stat) or [0, 0])[1])
            extra = dict(ratio=ratio, wins=wins, rounds=len(ratios), needed=need, best=b)
            if worst < 1 - g["max_regression"]:
                verdict, reason = "reject", f"one measure got {1 - worst:.0%} worse"
            elif ratio >= need and wins >= CFG["merge"]["min_wins"]:
                verdict, reason = "merge", f"{ratio - 1:+.1%} score, won {wins} of {len(ratios)} rounds"
            elif ratio >= CFG["merge"]["simplify_ratio"] and count("deletion") > count("insertion"):
                verdict, reason = "merge", f"simpler code at the same speed ({ratio - 1:+.1%})"
            else:
                verdict, reason = "reject", f"{ratio - 1:+.1%} score, won {wins} of {len(ratios)} rounds; needed {need - 1:+.1%}"
    except (RuntimeError, ValueError, KeyError, BrokenPipeError) as err:
        invalid(f"crashed: {err}")

    if a.dry_run and verdict == "merge":
        verdict = "dry-run (would merge)"
    record(a.dry_run, **row, metrics=m, score=score(m, base), quality=q, **extra, verdict=verdict, reason=reason)
    print(f"\nVERDICT: {verdict}: {reason}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in dict(baseline=cmd_baseline, noise=cmd_noise, judge=cmd_judge, holdout=cmd_holdout).items():
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--dry-run", action="store_true")
        s.add_argument("--battery", action="store_true", help="measure on battery; the ledger row says so")
        if name == "judge":
            s.add_argument("exp")
            s.add_argument("--idea", required=True)
    args = ap.parse_args()
    if not args.dry_run:
        preflight(args.battery)
    args.fn(args)
