"""Check per-conversation speed separately from pooled throughput and run-to-run noise."""
import argparse
import json
import numpy as np
from common import HERE, AGENT
from validation import check
from stats import vectors

DEV=("R","D4","F4","G4","H4","J4")


def summarize(names,reference):
    rows=[]
    for name in names:
        tasks,_=check(name,reference)
        rows.append(vectors(tasks))
    data=np.array(rows)
    assert data.shape==(len(names),len(reference),8)
    assert np.all(data[:,:,0]==data[:1,:,0]) and np.min(data[:,:,2])>0
    med=np.median(data,axis=0)
    rate=med[:,0]/med[:,2]
    all_rates=data[:,:,0].sum(axis=1)/data[:,:,2].sum(axis=1)
    assert np.isfinite(rate).all()
    quantiles=np.quantile(rate,[0,.1,.5,.9,1])
    return dict(names=list(names),tasks=len(reference),decoded=int(med[:,0].sum()),
                pooled_median=float(np.median(all_rates)),complete_runs=all_rates.tolist(),
                task_rate=rate.tolist(),at_least_300=int((rate>=300).sum()),above_318=int((rate>318).sum()),
                minimum=quantiles[0],p10=quantiles[1],median=quantiles[2],p90=quantiles[3],maximum=quantiles[4])


def panel(label,reference,arms):
    truth,_=check(reference)
    result={k:summarize(series,truth) for k,series in arms.items()}
    ref=np.array(result["R"]["task_rate"])
    assert len(ref)==40
    for k,r in result.items():
        ratio=np.array(r["task_rate"])/ref
        r.update(faster=int((ratio>1).sum()),median_task_gain=np.median(ratio)-1)
        print(label,k,r["at_least_300"],r["above_318"],r["faster"],
              *[round(r[q],1) for q in ("p10","median","p90")],flush=True)
    return result


def development(label):
    tag="multi" if label=="multi" else "dev"
    arms=DEV if label=="dev" else DEV+("I4",)
    return panel(tag,tag+"-R",{k:[tag+"-"+k] for k in arms})


def reporting():
    from reporting import frozen
    winner=frozen()
    comparisons={}
    for engine in ("cuda","asm"):
        label="confirm-"+engine
        z=json.loads((AGENT/"pairs"/(label+".json")).read_text())
        comparisons[label]=panel(label,"confirm-greedy",dict(zip(("R","D4"),z["arms"],strict=True)))
    for engine in ("cuda064","cuda","asm"):
        label="review-"+engine+"-agent"
        data=json.loads((HERE/(label+".json")).read_text())
        keys=list(dict.fromkeys(["R","D4",winner]))
        arms={k:[f"{label}-{k}-{i}" for i in range(5)] for k in keys}
        assert data["repeats"]==5 and data["different_outputs"]==0
        comps=panel(label,data["greedy"],arms)
        for k,v in comps.items():
            assert abs(v["pooled_median"]-data["controls"][k]["median"])<1e-6
        comparisons[label]=comps
    return comparisons


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("dev","complete","multi","report"))
    a=p.parse_args()
    results=reporting() if a.dataset=="report" else development(a.dataset)
    file=HERE/f"distribution-{a.dataset}.json"
    if file.exists():
        assert json.loads(file.read_text())==results
    else:
        with file.open("x") as f:
            json.dump(results,f,indent=2)
            f.write("\n")
