"""Task-level paired throughput, direct pass counts, coverage and phase diagnostics."""
import argparse
import collections
import json
import numpy as np
from lab import HERE
from play import DATA, load, compare_task
from shard import phases
from stage import path


def groups(task, r, p):
    at = p["pass"]
    length = len(r["prompt"]) + at
    yield "all"
    yield ("stop" if r["out"][at] in (2,11) else "answer") if r["prompt"][-1] == 13 else list(phases(r["out"]))[at]
    yield "ctx" + ("0-1023" if length < 1024 else "1024-2047" if length < 2048 else "2048-4095")
    yield "after_tool" if r["step"] else ("followup" if r["turn"] else "initial")
    if r["out"][at] in (14, 15):
        yield "call_marker"


def rollout(tasks):
    return {(t["id"], j, p["pass"]): p for t in tasks for j, r in enumerate(t["requests"]) for p in r["passes"]}


def study(tasks, vocab):
    summary = collections.defaultdict(collections.Counter)
    for t in tasks:
        for r in t["requests"]:
            for p in r["passes"]:
                pos = p["pass"]
                for group in groups(t, r, p):
                    row = summary[group]
                    row["passes"] += 1
                    row["tokens"] += p["delivered"]
                    row["accepted"] += p["accepted"]
                    row["no_accept"] += int(p["accepted"] == 0)
                    row["copy"] += int(p["source"] == 2)
                    row["extended"] += int(p["choices"] == 7)
                    row["width"] += len(p["pick"])
                    row["replayed"] += p["replay"]
                    row["draft"] += p["draft"]
                    row["verify_with_replay"] += p["check"]
                    if p["neural"] != -1:
                        row["first"] += 1
                        if p["neural"] != r["out"][pos]:
                            row["first_miss"] += 1
                            row["first_miss_known"] += int(r["out"][pos] in vocab)
                    for k in range(1, 8):
                        row[k] += int(p["accepted"] >= k)
    out = {}
    for k, row in sorted(summary.items()):
        n = row["passes"]
        out[k] = dict(passes=n, tokens=row["tokens"], tpp=row["tokens"]/n, accepted=row["accepted"]/n,
                      no_accept=row["no_accept"]/n, copy=row["copy"]/n, extended=row["extended"]/n,
                      width=row["width"]/n, replayed=row["replayed"]/n, draft_ms=row["draft"]*1000/n,
                      verify_ms=row["verify_with_replay"]*1000/n, first=row["first"],
                      first_miss=row["first_miss"], first_miss_known=row["first_miss_known"],
                      accepted_ge=[row[i]/n for i in range(1, 8)])
    return out


def vector(t):
    r = t["requests"]
    return [sum(len(x["out"])-1 for x in r), sum(len(x["passes"]) for x in r),
            sum(x["seconds"] - x["prefill"] for x in r), sum(x["seconds"] for x in r),
            sum(x["prefill"] for x in r), sum(len(x["prompt"]) for x in r), len(r),
            sum(x["ttft"] for x in r)]


def vectors(tasks):
    return np.array([vector(t) for t in tasks], dtype=float)


def bootstrap(a, b):
    assert len(a) == len(b) and len(a) > 0
    rng = np.random.default_rng(14631)
    ix = rng.integers(len(a), size=(10000, len(a)))
    point = float(a.sum()/b.sum() - 1)
    bounds = np.quantile(a[ix].sum(axis=1) / b[ix].sum(axis=1) - 1, [.025, .975])
    return dict(gain=point, interval=bounds.tolist(), wins=int((b < a).sum()), losses=int((b > a).sum()))


def report(name, reference=None, verbose=False):
    cfg = json.loads((DATA / f"{name}.config.json").read_text())
    tasks = list(load(name))
    x = vectors(tasks)
    tokens, passes, decode, total, prefill, prompts, requests, ttft = x.sum(0)
    result = dict(engine=cfg["engine"], weights=cfg["weights"], tasks=len(tasks), requests=int(requests),
                  prompts=int(prompts), decoded=int(tokens), decode_s=decode, seconds=total, prefill_s=prefill,
                  mean_ttft=ttft/requests, clipped=sum(t.get("clipped", False) for t in tasks),
                  ended=sum(r["ended"] for t in tasks for r in t["requests"]),
                  primary_ok=sum(t.get("state", {}).get("primary_ok", False) for t in tasks),
                  decode_tps=tokens/decode, prefill_tps=prompts/prefill, passes=int(passes))
    if passes:
        f = path(cfg["engine"], cfg["weights"]).parents[1] / "src/guesser.bin"
        vocab = set(np.fromfile(f, "<i4", np.fromfile(f, "<i4", 2)[1], offset=664).tolist())
        result["groups"] = study(tasks, vocab)
        result["tpp"] = tokens / passes
    if reference:
        old = list(load(reference))
        for a, b in zip(old, tasks, strict=True):
            compare_task(a, b)
        a = vectors(old)
        result["paired"] = dict(reference=reference, mismatches=0, decode=bootstrap(a[:, 2], x[:, 2]),
                                total=bootstrap(a[:, 3], x[:, 3]))
        if passes and a[:, 1].sum():
            result["paired"]["tpp"] = bootstrap(a[:, 1], x[:, 1])
            first, second = rollout(old), rollout(tasks)
            common = first.keys() & second.keys()
            both = [k for k in common if first[k]["neural"] >= 0 and second[k]["neural"] >= 0]
            expected = {(t["id"], j, k): v for t in tasks for j, r in enumerate(t["requests"]) for k, v in enumerate(r["out"])}
            result["paired"]["common"] = dict(starts=len(both),
                reference_correct=sum(first[k]["neural"] == expected[k] for k in both),
                candidate_correct=sum(second[k]["neural"] == expected[k] for k in both))
    print(name, json.dumps({k:v for k,v in result.items() if k != "groups"}), flush=True)
    if verbose:
        for k, v in result.get("groups", {}).items():
            print(k, v["passes"], f'{v["tpp"]:.3f} tok/pass {100*v["no_accept"]:.1f}% zero',
                  v["first_miss_known"], "/", v["first_miss"], "known first misses")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--reference")
    p.add_argument("--file", default="measurements.json")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    dest = HERE / a.file
    data = json.loads(dest.read_text()) if dest.exists() else {}
    for name in a.names:
        data[name] = report(name, a.reference, a.verbose)
    dest.write_text(json.dumps(data, indent=2) + "\n")
