"""Check the inference record without loading models or invoking either judge."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
import plot_hill_climbs as charts

PLATFORMS = {"mac": "M4 MacBook Air / Metal", "windows": "RTX 4070 / CUDA"}
PROMPTS = "e611906c452ab4eb060a2e2e5f2f5ff6ec922466970f9b5fc09d6d3c7858eb1c"
MODELS = {
    "Dory2.0-4B-NVFP4/model-00001-of-00002.safetensors":
        "39875ec0cc6e97bec5ed1a2834010f3366e7f97a02b4a072be1de9a9e7450376",
    "Dory2.0-4B-NVFP4/model-00002-of-00002.safetensors":
        "5a949eb7344ac73695a9db08d4d4e03df40419d15aed66b643b9ad689ae2d1e6",
    "Dory2.0-4B-NVFP4/tokenizer.json":
        "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
    "baseline/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4.gguf":
        "e7b9c78217f8bf02f140ec6c8a04dd6f300f42124a88099f1d9b7ad1f4d2bddd",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_ledger(rows, platform):
    base = None
    attempts = {}
    commits = set()
    for line, row in enumerate(rows, 1):
        where = f"{platform} ledger line {line}"
        require(not row.get("demo"), f"{where}: demo data")
        if row["kind"] == "baseline":
            require(row["verdict"] == "baseline" and row["score"] == 1, where)
            base = row["metrics"]
        else:
            require(row["kind"] == "experiment" and base is not None, where)
            key = row["id"]
            require(re.fullmatch(r"[0-9]{3}", key) and re.fullmatch(r"[a-z0-9-]+", row["slug"]), where)
            attempt, slug = attempts.get(key, (0, row["slug"]))
            require(row["attempt"] == attempt + 1 and row["slug"] == slug, f"{where}: attempt sequence")
            prefix = "exp" if platform == "mac" else "win"
            require(row["branch"] == f"{prefix}/{key}-{slug}", f"{where}: unexpected branch")
            attempts[key] = (row["attempt"], slug)
            note = ROOT / platform / "experiments" / f"{key}-{slug}.md"
            require(note.is_file(), f"{where}: missing {note.name}")
            for field in ("commit", "parent"):
                require(re.fullmatch(r"[0-9a-f]{7,40}", row[field]), f"{where}: {field}")
                commits.add(row[field])
            require(row["verdict"] in ("merge", "reject", "invalid"), where)
            if row["verdict"] == "invalid" and row.get("metrics") is None:
                continue
            require(all(math.isfinite(row["quality"][k]) for k in ("kl", "top1", "token_gap")), where)
        m = row["metrics"]
        require(all(math.isfinite(m[k]) and m[k] > 0 for k in ("decode", "prefill", "memory")), where)
        score = (m["decode"] / base["decode"] * (m["prefill"] / base["prefill"]) ** 0.25
                 * (base["memory"] / m["memory"]) ** 0.5)
        require(math.isclose(score, row["score"], rel_tol=1e-9), f"{where}: score differs from {score}")
    return commits


def check_snapshot(platform, snapshot, readme):
    ledger = f"{platform}/experiments/ledger.jsonl"
    source = git("show", f"{snapshot}:{ledger}").decode()
    base, attempts, last, revisions = charts.parse(source)
    svg = charts.render(PLATFORMS[platform], snapshot, base, attempts, last, revisions)
    require(svg == read(f"docs/figures/hill-climb-{platform}.svg"), f"{platform}: stale snapshot SVG")
    check_table(readme, f"{platform}/experiments/chart.html", base["metrics"], attempts,
                last["metrics"], last["score"])
    binary = git("show", f"{snapshot}:{platform}/src/guesser.bin")
    require(hashlib.sha256(binary).hexdigest() in read("docs/PROVENANCE.md"),
            f"{platform}: missing snapshot drafter digest")
    return source


def check_table(readme, chart, base, attempts, last, score):
    wins = sum(r["verdict"] == "merge" for r in attempts)
    metrics = [f"{base[k]:,.2f} → **{last[k]:,.2f}**"
               for k in ("decode", "prefill", "memory")]
    for i, key in enumerate(("decode", "prefill")):
        metrics[i] += f" ({last[key] / base[key]:.2f}×)"
    cells = metrics + [f"**{score:.2f}×**", f"{wins} / {len(attempts)}"]
    require(f"]({chart}) | " + " | ".join(cells) + " |" in readme,
            f"{chart}: README results differ from snapshot")


def check_series(directory, snapshot, base):
    ledger = f"{directory}/ledger.jsonl"
    source = read(ledger)
    for revision in (snapshot, base):
        if revision and git("ls-tree", revision, "--", ledger):
            previous = git("show", f"{revision}:{ledger}").decode()
            require(source.startswith(previous), f"{ledger}: earlier rows changed relative to {revision}")
    return [json.loads(line) for line in source.splitlines()]


def check_assembly(snapshot, readme, base):
    directory = "windows/asm/derived/experiments"
    rows = check_series(directory, snapshot, base)
    pinned = list(map(json.loads, git("show", f"{snapshot}:{directory}/ledger.jsonl").splitlines()))
    winner = next(r for r in reversed(pinned) if r["verdict"] == "merge")
    baseline, *_ = charts.parse(git("show", f"{snapshot}:windows/experiments/ledger.jsonl").decode())
    duel = winner["duel"]
    check_table(readme, "docs/figures/hill-climb-assembly.html", baseline["metrics"],
                pinned[1:], duel["candidate"], duel["score"])
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable, str(ROOT / "docs/snapshot_assembly.py"), snapshot,
                        "--out", folder], check=True)
        for suffix in ("html", "svg"):
            name = f"hill-climb-assembly.{suffix}"
            require((Path(folder) / name).read_text(encoding="utf-8") == read(f"docs/figures/{name}"),
                    f"assembly: stale {name}")
    print(f"assembly: {len(rows)} rows including D000, snapshot winner {winner['id']}")
    return {r["revision"] for r in rows}


def check_trainer(snapshot, base):
    directory = "windows/drafter/coupled"
    rows = check_series(directory, snapshot, base)
    status = json.loads(read(f"{directory}/status.json"))
    profile = json.loads(read(f"{directory}/active.json"))["profile"]
    winner = next(r for r in reversed(rows) if r["verdict"] == "merge")
    require(status["completed"] == len(rows) and status["decisions"] == [r["name"] for r in rows],
            "trainer: decision history differs from status")
    require(status["trainer"] == winner["name"] and status["config"] == winner["config"],
            "trainer: selected configuration differs from the last promotion")
    require(status["version"] == json.loads(read(f"{directory}/{profile}"))["version"],
            "trainer: active timing profile differs from status")
    print(f"trainer: {len(rows)} decisions, {winner['name']} selected, profile {profile}")


def check_links():
    for path in git("ls-files", "-z", "*.md").decode().split("\0"):
        if not path:
            continue
        for link in re.findall(r"\]\(([^)]+)\)", read(path)):
            target = link.partition("#")[0]
            if target and not re.match(r"[a-z]+:", target):
                require((ROOT / path).parent.joinpath(target).exists(), f"{path}: missing {link}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Require existing ledger lines to match this Git commit")
    parser.add_argument("--strict-history", action="store_true", help="Fail on unavailable historical commits")
    parser.add_argument("--models", type=Path, help="Also hash the downloaded models under this directory")
    args = parser.parse_args()
    readme = read("README.md")
    snapshot = re.search(r"^Benchmark snapshot `([0-9a-f]{40})`", readme, re.M)
    require(snapshot, "README snapshot commit missing")
    require(hashlib.sha256(read("bench/prompts.json").encode()).hexdigest() == PROMPTS,
            "Frozen v1 prompt IDs changed")
    check_links()
    commits = check_assembly(snapshot[1], readme, args.base)
    check_trainer(snapshot[1], args.base)
    for platform in PLATFORMS:
        ledger = f"{platform}/experiments/ledger.jsonl"
        source = read(ledger)
        previous = check_snapshot(platform, snapshot[1], readme)
        require(source.startswith(previous), f"{ledger}: snapshot history changed")
        if args.base:
            previous = git("show", f"{args.base}:{ledger}").decode()
            require(source.startswith(previous), f"{ledger}: earlier rows changed relative to {args.base}")
        rows = [json.loads(line) for line in source.splitlines()]
        commits.update(verify_ledger(rows, platform))
        page = read(f"{platform}/experiments/chart.html")
        payload = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
        require(payload and json.loads(payload[1]) == rows, f"{platform}: HTML differs from ledger")
        print(f"{platform}: {len(rows)} rows verified, including baselines")
    reachable = git("rev-list", "--all").decode().splitlines()
    missing = sorted(c for c in commits if sum(h.startswith(c) for h in reachable) != 1)
    if missing:
        message = "Unavailable or ambiguous commits in this clone: " + ", ".join(missing)
        require(not args.strict_history, message)
        print("Warning:", message, file=sys.stderr)
    if args.models:
        for name, expected in MODELS.items():
            with (args.models / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            require(actual == expected, f"Unexpected SHA-256 for {name}: {actual}")
            print(f"{name}: {actual}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Benchmark check failed: {error}")
