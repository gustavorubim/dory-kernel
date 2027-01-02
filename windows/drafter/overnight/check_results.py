"""Read-only verification of the overnight study. Default mode needs just Python and Git records."""
import argparse
import json
import math
from pathlib import Path
from statistics import median, geometric_mean

HERE=Path(__file__).resolve().parent
ENGINES=("cuda064","asm","cuda")
ARMS=("R","D4","I4")


def read(name):
    return json.loads((HERE/(name+".json")).read_text(encoding="utf8"))


def exact(a,b):
    assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),(a,b)


def selection():
    result=read("agent-selection")
    scores={}
    for k,row in result["arms"].items():
        tasks=row["measurements"]
        ratios=[1+tasks[group]["vs_D4"][metric]["gain"]
                for group in ("dev","multi") for metric in ("decode","emitted")]
        score=geometric_mean(ratios)*(2.868e9/(2.868e9+row["bytes"]-30089704))**.5
        exact(score,row["score"])
        valid=all(tasks[t]["vs_R"]["decode"]["gain"]>=-.01 for t in ("general","direct"))
        valid&=tasks["dev"]["vs_D4"]["decode"]["gain"]>=-.02
        valid&=all(tasks[t]["vs_R"]["decode"]["gain"]>.03 for t in ("dev","multi"))
        assert valid==row["eligible"]
        for t in ("dev","multi"):
            assert tasks[t]["tasks"]==40
            exact(tasks[t]["decoded"]/tasks[t]["passes"],tasks[t]["emitted"])
        if valid and score>=1.005:
            scores[k]=score
    assert max(scores,key=scores.get)==result["selected"]=="I4"
    assert result["arms"]["I4"]["sha256"]==read("I4")["exported"]==read("speed-064agent")["net"]
    assert read("mix-repeat")["frozen"]=="I4"
    assert read("review-audit")["overlap"]==0
    for group in read("attribution").values():
        for arm in group.values():
            assert arm["passes"]+arm["extra"]==arm["decoded"]
            for axis in arm["groups"].values():
                assert sum(part["endings"] for part in axis.values())==arm["passes"]
                assert sum(part["passes_saved"] for part in axis.values())==group["R"]["passes"]-arm["passes"]


def local_check(row):
    import common
    from validation import check
    from play import DATA
    from replay_check import verify
    from engineering import Review
    from stats import vectors
    ref,cfg=check(row["greedy"])
    assert cfg["single"] and len(ref)==row["tasks"]
    if row["kind"]=="agent":
        assert verify(ref,Review,"review")==row["calls"]
    for key in ARMS:
        for i in range(row["repeats"]):
            label=f'review-{row["engine"]}-{row["kind"]}-{key}-{i}'
            tasks,where=check(label,ref)
            assert where["weights"]==key and where["engine"]==row["engine"]
            assert where["source"]==row["greedy"] and where["warm"]
            rate=json.loads((DATA/(label+".summary.json")).read_text())["rate"]
            x=vectors(tasks).sum(axis=0)
            assert x[0]+x[6]==row["tokens"] and x[6]==row["requests"]
            exact(x[0]/x[2],rate)
            pair="R-D4" if key=="D4" else "R-I4"
            exact(rate,row["comparisons"][pair]["runs"][int(key!="R")][i])
            if row["kind"]=="agent":
                assert verify(tasks,Review,"review")==row["calls"]


def review(local):
    count=outputs=0
    expected={"agent":(40,181,35196,13),"general":(48,48,7680,48),"direct":(48,48,5458,26)}
    distribution=read("distribution-report")
    for engine in ENGINES:
        for task,info in expected.items():
            label=f"review-{engine}-{task}"
            if (engine,task)==("asm","general"):
                assert not (HERE/(label+".json")).exists()
                continue
            row=read(label)
            assert tuple(row[k] for k in ("tasks","requests","tokens","capped"))==info
            assert (row["engine"],row["kind"])==(engine,task)
            assert row["repeats"]==5 and row["different_outputs"]==0 and row["stable"]
            assert row["order"]==[list(ARMS if i%2==0 else reversed(ARMS)) for i in range(5)]
            if task=="agent":
                assert row["different_states"]==0 and row["rerendered_runs"]==15
            for pair,s in row["comparisons"].items():
                a,b=pair.split("-")
                for key,seq,mid in zip((a,b),s["runs"],s["median_tps"],strict=True):
                    assert len(seq)==5 and min(seq)>0
                    exact(mid,median(seq))
                    exact(mid,row["controls"][key]["median"])
                    exact((max(seq)-min(seq))/mid,row["controls"][key]["spread"])
                    assert row["controls"][key]["spread"]<=.05
                    if task=="agent":
                        d=distribution[label][key]
                        exact(mid,d["pooled_median"])
                        assert sum(t>=300 for t in d["task_rate"])==d["at_least_300"]
                change=[y/x-1 for x,y in zip(*s["runs"],strict=True)]
                exact(median(change),s["median_speedup"])
                assert sum(r>0 for r in change)==s["pairs_faster"]
            if local:
                local_check(row)
            count+=15
            outputs+=row["tokens"]*15
    assert (count,outputs)==(120,2059830)
    print("Independent timing comparisons",count,"complete runs,",outputs,"output IDs with repeats")


def incidents(local):
    failure=read("ordinary-divergence")
    assert (failure["index"],failure["offset"],failure["completed"])==(39,156,39)
    for arm in failure["replays"]:
        for r in arm["trials"]:
            assert r["positions"]==([156] if arm["engine"]=="asm" else [])
    if local:
        from investigate import original
        original()
    n=read("native-checks")
    assert sum(n["tokens"].values())==48334
    assert all(v["same_bits"] for v in n["hidden"].values())
    assert not any(n["d029_vs_055"].values())
    for key in ("C055","D029","C064"):
        row=n["greedy"][key]["versus_061"]
        assert row==dict(general=[] if key=="C064" else [[39,156]],agent=[],direct=[])
    for engine in ENGINES:
        for arm in ARMS:
            for kind,r in n["within_engine"][engine][arm].items():
                assert r["runs"]==(1 if (engine,kind)==("asm","general") else 5)
                assert not r["disagreements"]
    for mode,configs in read("transition").items():
        for key,result in configs.items():
            assert result["token"]==(11092 if key in ("C055","C060","D029") else 27597)
            if key in ("D029","C060"):
                assert result["same_as_055"]
    if local:
        from native_checks import measure
        import contextlib,io
        with contextlib.redirect_stdout(io.StringIO()):
            measure(read_only=True)
    print("The ASM cross-engine reasoning test remains failed, with no speed result.")
    print("All three drafters agree with each engine's single-step outputs on 48,334 IDs.")


def cache(engine,local):
    x=read(f"review-cache-{engine}")
    assert x["stable"] and x["repeats"]==len(x["runs"])==5 and x["different_outputs"]==0
    assert x["weights"]=="I4" and x["sha256"]==read("I4")["exported"]
    for k in ("control","on"):
        for metric,value in x["median"][k].items():
            exact(value,median(r[k][metric] for r in x["runs"]))
        for r in x["runs"]:
            y=r[k]
            assert (y["reused"],y["hits"])==((96000,141) if k=="on" else (0,0))
            assert (y["prompt"],y["requests"],y["decoded"])==(168292,181,35015)
    exact(x["paired_time_saved"],median(1-r["on"]["elapsed"]/r["control"]["elapsed"] for r in x["runs"]))
    assert x["edges"]["mismatches"]==0 and x["edges"]["peak_bytes"]==832634880
    if local:
        from cache_review import check, SOURCE, checked
        truth,_=check(SOURCE)
        for i,r in enumerate(x["runs"]):
            for mode in ("control","on"):
                _,totals=checked(engine,f"review-cache-{engine}-{i}-{mode}",mode,truth,"I4")
                assert r[mode]==totals
    print(engine,"cache checks",x["faster"],"of 5 faster")


def speed(label):
    x=read("speed-"+label)
    a,b=[[r["decode"] for r in x["observations"] if r["weights"]==k] for k in ("R",x["name"])]
    assert x["exact_outputs"]==384 and x["decoded"]==380 and x["stable_control"]
    for v,name in ((a,"control"),(b,"trial")):
        assert len(v)==5
        exact(median(v),x[name]["median"])
        exact(max(v),x[name]["peak"])
        exact((max(v)-min(v))/median(v),x[name]["spread"])
        assert sum(r>318 for r in v)==x[name]["over318"]
    exact(median(y/z for y,z in zip(b,a))-1,x["median_paired"])
    assert sum(y>z for y,z in zip(b,a))==x["wins"]
    assert x["control"]["spread"]<=.05
    return a,b


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--local",action="store_true",help="also replay local evidence without starting inference")
    args=p.parse_args()
    selection()
    incidents(args.local)
    review(args.local)
    for k in ("initial","second","064text"):
        speed(k)
    greedy=read("greedy-speed")
    assert greedy["outputs"]==384 and len(set(greedy["hashes"].values()))==1
    assert not any(greedy["differences"].values())
    for k in ("064reverse","D029agent"):
        record=read("speed-"+k)
        assert record["reference_sha256"]==greedy["hashes"]["C064"]
        assert record["reverse"]==(k=="064reverse")
        assert record["exe"]==greedy["asm" if k=="D029agent" else "cuda"]
    for family,blocks in (("064",["064agent","064reverse"]),("D029",["D029agent"])):
        control,trial=[],[]
        for block in blocks:
            rec=read("speed-"+block)
            assert rec["net"]==read("I4")["exported"]
            a,b=speed(block)
            control.extend(a)
            trial.extend(b)
        gain=median(y/x-1 for x,y in zip(control,trial,strict=True))
        print(family,len(trial),"pairs",round(median(control),2),round(median(trial),2),
              f"{gain:+.2%}",sum(y>318 for y in trial),"above 318")
    for engine in ENGINES:
        cache(engine,args.local)
