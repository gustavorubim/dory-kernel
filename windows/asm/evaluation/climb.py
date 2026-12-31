"""Trusted assembly-side judge. Invoke only from the clean win-asm/best worktree."""
import argparse
import json
import re
from baseline import LEDGER, append, paired, session_check, timestamp
from checks import build_at, engine, headroom
from lab import CONTROL, HERE, ROOT, check, exclusive, git, quality, stage


def history():
    return [json.loads(line) for line in LEDGER.read_text().splitlines()]


def candidate(name, records):
    match = re.fullmatch(r"(\d{3})-([a-z0-9-]+)", name)
    check(match and int(match[1]) > 0, "Expected NNN-slug")
    folder = ROOT / ("worktrees/win-asm-" + name) / "windows/asm"
    check(git(HERE, "branch", "--show-current") == "win-asm/best", "Wrong judge checkout")
    check(git(folder, "branch", "--show-current") == "win-asm/" + name, "Wrong candidate")
    check(not git(folder, "status", "--porcelain"), "Dirty candidate")
    base = git(HERE, "rev-parse", "HEAD")
    rev = git(folder, "rev-parse", "HEAD")
    check(git(folder, "merge-base", base, rev) == base, "Rebase on latest assembly best")
    changed = git(folder, "diff", "--no-renames", "--name-only", base, rev).splitlines()
    note = "windows/asm/experiments/" + name + ".md"
    check(note in changed, "Missing prediction")
    for path in changed:
        check(path == note or path.startswith("windows/asm/src/") or path == "windows/asm/build.cmd",
              "Outside experiment scope: " + path)
    first = git(folder, "rev-list", "--reverse", base+".."+rev).splitlines()[0]
    check(git(folder, "diff", "--name-only", base, first) == note, "Commit prediction first")
    ident = "A" + match[1]
    prior = [r for r in records if r["id"] == ident]
    check(len(prior) < 3 and all(r["name"] == name and r["verdict"] != "merge" for r in prior)
          and all(r["revision"] != rev for r in prior), "Closed, reused or unchanged attempt")
    check(int(ident[1:]) >= max(int(row["id"][1:]) for row in records), "Number reused")
    stat = git(folder, "diff", "--numstat", base, rev, "--", "src", "build.cmd").splitlines()
    check(stat, "No implementation change")
    delta = sum(int(line.split()[0]) - int(line.split()[1]) for line in stat)
    return folder, dict(id=ident, name=name, attempt=len(prior)+1, revision=rev, base=base,
                        net_lines=delta, start=timestamp())


def exact(j, tree):
    words = json.loads((ROOT / "build/fresh.json").read_text())
    stream = sum(words, [])
    cases = [(words[0], 48), (words[1], 48)] + [(stream[:k], 16) for k in (1, 8, 9, 255, 257, 521)]
    cases.append(cases[0])
    with engine(j, CONTROL) as ctl:
        wanted = [ctl.generate(p, n)[0] for p, n in cases]
    with engine(j, tree) as trial:
        for (p, n), ref in zip(cases, wanted):
            got = trial.generate(p, n)[0]
            if got != ref:
                diff = next((i for i, z in enumerate(zip(got, ref)) if z[0] != z[1]), len(got))
                raise RuntimeError(f"Greedy mismatch {len(p)}+{n} at {diff}")
    return sum(len(row) for row in wanted)


def verdict(j, rec):
    result = rec["duel"]
    rules = j.CFG["merge"]
    if min(result["components"].values()) < 1 - j.CFG["gates"]["max_regression"]:
        return "reject", "Component regression"
    if result["median"] >= 1+rec["floor"] and result["wins"] >= rules["min_wins"]:
        return "merge", "Score and wins passed"
    if result["median"] >= rules["simplify_ratio"] and rec["net_lines"] < 0:
        return "merge", "Simpler at equal speed"
    return "reject", "Insufficient score gain or wins"


def judge_change(name, idea):
    j = session_check()
    records = history()
    check(records[0]["verdict"] == "baseline", "A000 needs review")
    folder, rec = candidate(name, records)
    rec.update(idea=idea, floor=records[0]["floor"], verdict="invalid")
    with exclusive(j):
        try:
            rec["incumbent_build"] = build_at()
            rec["build"] = build_at(folder)
            print("Built fresh pair", rec["base"][:9], rec["revision"][:9],
                  rec["build"]["ptxas"], flush=True)
            with stage() as best, stage(folder / "build") as trial:
                rec["quality"] = quality(j, trial)
                print("Quality", rec["quality"], flush=True)
                rec["greedy"] = exact(j, trial)
                rec["headroom"] = headroom(j, trial)
                print("Greedy tokens", rec["greedy"], "+128 |", rec["headroom"], flush=True)
                rec["duel"] = paired(j, best, trial)
                check(git(folder, "rev-parse", "HEAD") == rec["revision"] and
                      not git(folder, "status", "--porcelain"), "Candidate changed")
                rec["verdict"], rec["reason"] = verdict(j, rec)
                score = rec["duel"]["score"]
                rec["vs_A000"] = score / records[0]["external"]["score"]
                rec["vs_055"] = score / j.score(records[0]["external"]["reference"], j.baseline())
                print("Result", rec["duel"]["candidate"], "score", score,
                      "paired ratio", rec["duel"]["median"], "wins", rec["duel"]["wins"], flush=True)
        except Exception as exc:
            rec["reason"] = str(exc)
            raise
        finally:
            rec["end"] = timestamp()
            append(rec)
            print(rec["id"], rec["verdict"], rec.get("reason", "Interrupted"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--idea", required=True)
    args = parser.parse_args()
    judge_change(args.name, args.idea)
