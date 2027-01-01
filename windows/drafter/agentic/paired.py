"""Run serial paired replays with exact tokens and task-level uncertainty, outside both judges."""
import argparse
import json
import numpy as np
from lab import LAB, HERE
from play import DATA, run, load
from stats import bootstrap, vectors


def contrast(base, cand):
    assert np.array_equal(base[:, 0], cand[:, 0])
    out = dict(decode=bootstrap(base[:, 2], cand[:, 2]), elapsed=bootstrap(base[:, 3], cand[:, 3]),
               prefill=bootstrap(base[:, 4], cand[:, 4]))
    if base[:, 1].sum() and cand[:, 1].sum():
        out["tpp"] = bootstrap(base[:, 1], cand[:, 1])
    return out


def summarize(names, dest=None):
    arms = {}
    for group in names:
        points, arrays = [], []
        for name in group:
            summary = json.loads((DATA / f"{name}.summary.json").read_text())
            z = vectors(list(load(name)))
            assert int(z[:, 0].sum()) == summary["decoded"]
            points.append(summary["rate"])
            arrays.append(z)
        # Use component-wise task medians to absorb isolated timing outliers, and
        # also report the median throughput and direction across entire runs.
        arms[tuple(group)] = np.median(np.array(arrays), axis=0), points
    (base, a), (cand, b) = arms.values()
    result = contrast(base, cand)
    result.update(arms=list(arms), runs=[a, b], tasks=len(base), decoded=int(base[:,0].sum()),
                  median_tps=[float(np.median(a)), float(np.median(b))],
                  median_speedup=float(np.median(np.array(b)/a)-1), pairs_faster=sum(y>x for x, y in zip(a, b)))
    print(json.dumps(result), flush=True)
    if dest:
        dest.write_text(json.dumps(result, indent=2) + "\n")
    return result


def pair(tag, source, engine, reference, trial, repeats, start, count, summarize_only):
    assert repeats >= 1
    arms = [[f"{tag}-{k}-{i}" for i in range(repeats)] for k in (reference, trial)]
    if not summarize_only:
        for i in range(repeats):
            for j in [i % 2, 1 - i % 2]:
                name = arms[j][i]
                args = dict(engine=engine, weights=[reference, trial][j], source=source, start=start, count=count, warm=True)
                if (DATA / f"{name}.summary.json").exists():
                    existing = json.loads((DATA / f"{name}.config.json").read_text())
                    assert all(existing[k] == v for k,v in args.items())
                    continue
                run(name, **args)
    out = HERE / "pairs"
    out.mkdir(exist_ok=True)
    summarize(arms, out / f"{tag}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("source")
    p.add_argument("engine", choices=["cuda", "asm", "trace"])
    p.add_argument("reference")
    p.add_argument("trial")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--summarize-only", action="store_true")
    pair(**vars(p.parse_args()))
