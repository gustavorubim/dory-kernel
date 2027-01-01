"""Check completed clean runs against the frozen single-token reference and summarize complete tasks too."""
import argparse
import json
import numpy as np
from lab import HERE
from play import DATA
from stats import bootstrap
from validation import stats_one


def aggregate(engine, ref, count):
    base, _, ctrl = stats_one(ref)
    assert ctrl["single_step"] and ctrl["tasks"] == 40
    complete = np.array([not x["clipped"] for x in base])
    primary = sum(t["state"]["primary_ok"] for t in base)
    results = {arm: [] for arm in ["R", "D4"]}
    speeds = {arm: [] for arm in results}
    for k in range(count):
        for arm in results:
            run = f"confirm-{engine}-{arm}-{k}"
            _, v, stats = stats_one(run, base)
            assert stats["engine"] == engine and stats["weights"] == arm
            results[arm].append(v)
            speeds[arm].append(float(stats["decode_tps"]))
    ranges = {}
    for arm, values in speeds.items():
        ranges[arm] = float((max(values)-min(values))/np.median(values))
    before, after = [np.mean(np.asarray(vals), axis=0) for vals in results.values()]
    record = dict(engine=engine, pairs=count, matched_outputs_per_run=ctrl["tokens"],
                  max_prompt=max(len(r["prompt"]) for t in base for r in t["requests"]),
                  clipped=ctrl["clipped"], requests=ctrl["requests"], primary_ok=primary,
                  decode_tps=speeds, spread_over_median=ranges)
    for group, ix in (("all",np.ones_like(complete)), ("complete",complete), ("clipped_only",~complete)):
        if not ix.any():
            continue
        a, b = before[ix], after[ix]
        assert np.array_equal(a[:,0],b[:,0])
        record[group] = dict(tasks=len(a), tokens=int(a[:,0].sum()), rates=[v[:,0].sum()/v[:,2].sum() for v in (a,b)],
                             decode=bootstrap(a[:,2],b[:,2]), service=bootstrap(a[:,3],b[:,3]),
                             seconds=[v[:,3].sum() for v in (a,b)])
    return record


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("engine",choices=["cuda","asm"])
    parser.add_argument("count",type=int)
    parser.add_argument("--reference",default="confirm-greedy")
    args=parser.parse_args()
    record=aggregate(args.engine,args.reference,args.count)
    for name in ("all","complete","clipped_only"):
        if name in record:
            print(name,record[name]["tasks"],record[name]["rates"],record[name]["decode"])
    print("rate ranges divided by medians",record["spread_over_median"])
    out=HERE / "pairs" / f"sensitivity-{args.engine}.json"
    out.write_text(json.dumps(record,indent=2)+"\n")
