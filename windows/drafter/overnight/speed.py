"""Frozen paired diagnostic on one pinned binary. Run once per declared comparison."""
import argparse
import hashlib
import json
import math
import shutil
import statistics as st
from common import AGENT, HERE, NIGHT, RUNS, digest, preflight, remaining
from port063 import ARCHIVE, EXE, WEIGHTS, WORK, Observed, bench, prepare


def select(arms):
    aggregate = {}
    for name in arms:
        assert name.isalnum()
        rec=json.loads((HERE/f"{name}.json").read_text())
        live=json.loads((HERE/f"live-{name}.json").read_text())
        assert rec["exported"]==live["weights"]==digest(RUNS/(name+".bin"))
        values=[rec["vs_R"]+1]
        for kind in ("general","direct"):
            z=live["workloads"][kind]
            assert z["different_tokens"]==0
            values.append(z["candidate"]["decode_tps"]/z["reference"]["decode_tps"])
        aggregate[name]=dict(calibration=values[0], reasoning=values[1], direct=values[2],
                             positive=sum(v>1 for v in values),geometric=st.geometric_mean(values),
                             net=rec["exported"])
    choices=[k for k,row in aggregate.items() if row["positive"]>=2 and row["geometric"]>1]
    selected=max(choices,key=lambda k:aggregate[k]["geometric"]) if choices else None
    return dict(selection=aggregate,selected=selected)


def freeze(label,arms):
    dest=HERE/f"selection-{label}.json"
    plan=select(arms)
    print(json.dumps(plan,indent=2),flush=True)
    with dest.open("x") as f:
        json.dump(plan,f,indent=2)
        f.write("\n")


def experiment(label,control):
    spec=json.loads((HERE/f"selection-{label}.json").read_text())
    assert spec==select(spec["selection"])
    name=spec["selected"]
    if name is None:
        raise ValueError("No eligible candidate")
    prepare()
    for src,rel,expected in ((ARCHIVE/"build/dory.exe","build/dory.exe",EXE),
                             (RUNS/(name+".bin"),"src/guesser.bin",spec["selection"][name]["net"])):
        dst=WORK/name/"windows"/rel
        assert digest(src)==expected
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst)
        assert digest(dst)==expected
    measure(label,control,name,spec["selection"][name]["net"],WORK,EXE)


def output_id(tokens):
    values=json.dumps(tokens,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(values.encode("ascii")).hexdigest()


def measure(label,control,name,net,work,binary,reverse=False,truth=None):
    ok=json.loads((AGENT/f"pairs/control{control}.json").read_text())
    assert ok["identical"] and ok["stable_control"] and ok["control_range_over_median"]<=.05
    log=NIGHT/f"speed-{label}.jsonl"
    dest=HERE/f"speed-{label}.json"
    if dest.exists() or log.exists():
        raise FileExistsError("Keep original trials")
    for key,sha in (("R",WEIGHTS["R"][1]),(name,net)):
        assert digest(work/key/"windows/build/dory.exe")==binary
        assert digest(work/key/"windows/src/guesser.bin")==sha
    assert bench.CFG["ctx"]==4096 and bench.CFG["loops"]==2 and bench.CFG["generate_tokens"]==96
    bench.cool_down()
    preflight(1100)
    bench.preflight()
    observations=[]
    expected=None
    with log.open("x") as f:
        for i in range(5):
            first=(i+int(reverse))%2
            for j in (first,1-first):
                key=("R",name)[j]
                bench.cool_down()
                preflight(120)
                out=[]
                result=bench.speed_run(lambda t:Observed(t,out),work/key,"speed")
                assert len(out)==4 and all(len(v)==96 for v in out)
                if truth is not None and output_id(out)!=truth:
                    raise ValueError("Timed output differs from single-step generation")
                if expected is None:
                    expected=out
                assert out==expected
                row=dict(pair=i,weights=key,**result)
                observations.append(row)
                f.write(json.dumps(row)+"\n")
                f.flush()
                print(label,i,key,round(result["decode"],2),round(result["prefill"],2),flush=True)
    ref,trial=[[r for r in observations if r["weights"]==k] for k in ("R",name)]
    def stats(arm):
        rates=[r["decode"] for r in arm]
        return dict(median=st.median(rates),peak=max(rates),minimum=min(rates),
                    spread=(max(rates)-min(rates))/st.median(rates),over318=sum(x>318 for x in rates))
    a,b=stats(ref),stats(trial)
    ratios=[y["decode"]/x["decode"] for x,y in zip(ref,trial)]
    scores=[bench.score(y,x) for x,y in zip(ref,trial)]
    clean=a["spread"]<=.05
    result=dict(name=name,fixture="speed",exe=binary,net=net,
                stable_control=clean,control=a,trial=b,exact_outputs=384,decoded=380,
                median_paired=st.median(ratios)-1,wins=sum(x>1 for x in ratios),score_ratios=scores,
                control_review=control,observations=observations)
    if truth is not None:
        result.update(reference_sha256=truth,reverse=reverse)
    with dest.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(a,b,result["median_paired"],result["wins"],flush=True)
    if not clean:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","measure"])
    p.add_argument("label")
    p.add_argument("arms",nargs="*")
    p.add_argument("--control",default="1")
    a=p.parse_args()
    assert a.label.isalnum() and a.control.isalnum()
    if a.action=="freeze":
        assert a.arms
        freeze(a.label,a.arms)
    else:
        assert not a.arms
        experiment(a.label,a.control)
