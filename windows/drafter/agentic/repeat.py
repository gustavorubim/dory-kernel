"""Independent A/A review after drift, plus locked post-selection replays. No official records."""
import argparse
import json
import statistics
from lab import HERE, preflight
from port063 import WORK, prepare, bench, Observed
from validation import stats_one, check
from paired import summarize
from play import DATA, run

PAIRS=HERE/"pairs"


def archive(label, same):
    prepare()
    target=PAIRS/f"{label}.json"
    log=WORK/f"{label}.jsonl"
    if target.exists() or log.exists():
        raise FileExistsError("Preserve all observations")
    bench.cool_down()
    preflight(300)
    bench.preflight()
    observations=[]
    expected=None
    with log.open("x") as f:
        for i in range(5):
            for j in (i%2,1-i%2):
                arm="R" if same or not j else "D4"
                bench.cool_down()
                preflight(120)
                out=[]
                result=bench.speed_run(lambda t:Observed(t,out),WORK/arm,"speed")
                assert len(out)==4 and all(len(ids)==96 for ids in out)
                if expected is None:
                    expected=out
                assert expected==out
                row=dict(pair=i,arm=j,weights=arm,**result)
                f.write(json.dumps(row)+"\n")
                f.flush()
                observations.append(row)
                print(label,i,j,arm,round(result["decode"],2),round(result["prefill"],2),flush=True)
    a,b=[[r for r in observations if r["arm"]==j] for j in [0,1]]
    score=[bench.score(y,x) for x,y in zip(a,b)]
    gains=[y["decode"]/x["decode"]-1 for x,y in zip(a,b)]
    ratios=[r["decode"] for r in observations if r["weights"]=="R"]
    drift=(max(ratios)-min(ratios))/statistics.median(ratios)
    noise=max(abs(s-1) for s in score) if same else None
    valid=drift<=.05 and (not same or noise<=.05)
    record=dict(identical=same,stable_control=valid,control_range_over_median=drift,
                largest_identical_score_change=noise,score_ratios=score,
                medians=[bench.median(v) for v in (a,b)],paired_decode=gains,
                median_paired_decode=statistics.median(gains),matched_tokens=384,observations=observations)
    with target.open("x") as f:
        json.dump(record,f,indent=2)
        f.write("\n")
    print("R range",drift,"A/A score noise",noise,"stable",valid,"median paired",record["median_paired_decode"],flush=True)
    if not valid:
        raise SystemExit(2)


def ordinary():
    for kind in ("general","direct"):
        base="ordinary-"+kind
        ref,_,_=stats_one(base+"-R")
        groups=[[base+"-"+k] for k in ("R","D4")]
        for i in range(1,5):
            j=(i+int(kind=="direct"))%2
            for arm in [j,1-j]:
                key=("R","D4")[arm]
                name=f"{base}-{key}-{i}"
                args=dict(engine="cuda",weights=key,warm=True,source=base+"-R")
                if (DATA / f"{name}.summary.json").exists():
                    _,cfg=check(name,ref)
                    assert all(cfg[k]==v for k,v in args.items())
                else:
                    run(name,**args)
                groups[arm].append(name)
        for group in groups:
            for name in group:
                check(name,ref)
        summarize(groups, PAIRS / f"{base}.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["control","repeat","ordinary"])
    p.add_argument("label")
    args=p.parse_args()
    if not args.label.isalnum():
        raise ValueError("Use a unique alphanumeric label")
    prior=PAIRS/f"control{args.label}.json"
    if args.action=="control":
        archive("control"+args.label,True)
    else:
        assert json.loads(prior.read_text())["stable_control"]
        if args.action=="repeat":
            archive("repeat"+args.label,False)
        else:
            ordinary()
