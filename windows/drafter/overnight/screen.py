"""Time only development workloads. Also verify exact proposal traces before the U study."""
import argparse
import json
import numpy as np
from common import HERE, RUNS, digest
from play import DATA, compare_task, run, load
from stats import bootstrap, vectors, rollout
from validation import check

SOURCES = ("dev", "general", "direct")


def observe(name, kind, count=0):
    assert kind in (*SOURCES,"multi") and name.isalnum()
    src = kind + "-R"
    label = kind + "-" + name
    expected = dict(engine="trace", weights=name, source=src, warm=True, count=count)
    if not (DATA / (label + ".summary.json")).is_file():
        run(label, **expected)
    tasks, config = check(label)
    assert all(config[k] == v for k, v in expected.items())
    ref, _ = check(src)
    if count:
        ref = ref[:count]
    for a, b in zip(ref, tasks, strict=True):
        compare_task(a, b)
    return ref, tasks


def passes(tasks):
    return [p for t in tasks for r in t["requests"] for p in r["passes"]]


def initial():
    ref, tasks = observe("U0", "dev", 4)
    left, right = passes(ref), passes(tasks)
    for a,b in zip(left, right, strict=True):
        for k in a.keys() | b.keys():
            if k not in ("draft", "check"):
                assert a[k] == b[k], (k, a[k], b[k])
    metrics = dict(tasks=len(tasks), passes=len(left), guesses=sum(len(p["pick"]) for p in right),
                   accepted=sum(p["accepted"] for p in right), replay=sum(p["replay"] for p in right),
                   tokens=sum(len(r["out"]) for t in tasks for r in t["requests"]), mismatches=0,
                   weights=digest(RUNS/"U0.bin"))
    print(metrics, flush=True)
    return metrics


def stats(tasks):
    p = passes(tasks)
    nt, n, sec, elapsed, pre, prompt, requests, ttft = vectors(tasks).sum(axis=0)
    m = len(p)
    assert nt == sum(q["delivered"] for q in p) and m == n
    return dict(tasks=len(tasks), requests=int(requests), tokens=int(nt+requests), decoded=int(nt),
                passes=m, accepted=sum(q["accepted"] for q in p)/m, emitted=nt/n,
                zero=sum(q["accepted"] == 0 for q in p)/m, extension=sum(q["choices"] == 7 for q in p)/m,
                mean_replay=sum(q["replay"] for q in p)/m, draft_us=sum(q["draft"] for q in p)*1e6/m,
                verify_ms=sum(q["check"] for q in p)*1e3/m, decode_tps=nt/sec, service_s=elapsed)


def starts(left,right):
    a,b = rollout(left), rollout(right)
    keys = [k for k in a.keys() & b.keys() if a[k]["neural"]>=0 and b[k]["neural"]>=0]
    correct = {(t["id"],j,k): n for t in left for j,r in enumerate(t["requests"]) for k,n in enumerate(r["out"])}
    hits = [[m[k]["neural"]==correct[k] for k in keys] for m in (a,b)]
    return dict(comparable=len(keys),reference_correct=sum(hits[0]),trial_correct=sum(hits[1]),
                fixed=sum(y and not x for x,y in zip(*hits)),lost=sum(x and not y for x,y in zip(*hits)))


def screen(name):
    result = {"weights": digest(RUNS/(name+".bin")), "workloads":{}}
    assert result["weights"] == json.loads((HERE/f"{name}.json").read_text())["exported"]
    for kind in SOURCES:
        a,b = observe(name, kind)
        x,y = vectors(a),vectors(b)
        assert np.array_equal(x[:,0],y[:,0])
        row = dict(reference=stats(a), candidate=stats(b), different_tokens=0, first=starts(a,b),
                   change_emitted=bootstrap(x[:,1],y[:,1]),change_decode=bootstrap(x[:,2],y[:,2]))
        result["workloads"][kind] = row
        print(name,kind,row["candidate"]["decode_tps"],row["candidate"]["emitted"],row["change_emitted"],flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    args = p.parse_args()
    assert args.name.isalnum()
    dest = HERE / f"live-{args.name}.json"
    if dest.exists():
        raise FileExistsError(dest)
    row = initial() if args.name == "U0" else screen(args.name)
    with dest.open("x") as f:
        json.dump(row, f, indent=2)
        f.write("\n")
