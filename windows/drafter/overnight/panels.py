"""Development-only comparison of seven candidates across disjoint tool families."""
import argparse
import json
from statistics import geometric_mean
from common import HERE, AGENT, RUNS, digest
from screen import observe, starts, stats
from validation import check
from play import DATA, compare_task
from stats import vectors, bootstrap
from trial import D4
from stage import WEIGHTS, path
from workflows import inspect

ARMS = ("R","D4","F4","G4","H4","J4","I4")
FIRST = ("D4","F4","G4","H4","J4","I4")


def record(name):
    if name=="R":
        return WEIGHTS["R"][1]
    if name=="D4":
        return D4
    return json.loads((HERE/f"{name}.json").read_text())["exported"]


def measurements():
    inspect("dev")
    reference,_ = check("multi-R")
    for name in ARMS:
        f=path("trace",name).parents[1]/"src/guesser.bin"
        assert digest(f)==record(name)
        if name!="R":
            _,t=observe(name,"multi")
            print(name,stats(t)["decode_tps"],stats(t)["passes"],flush=True)


def comparison(ref,t):
    for a,b in zip(ref,t,strict=True):
        compare_task(a,b)
    x,y = vectors(ref), vectors(t)
    return dict(decode=bootstrap(x[:,2],y[:,2]),emitted=bootstrap(x[:,1],y[:,1]),first=starts(ref,t))


def select():
    dest=HERE/"agent-selection.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows = {}
    for arm in ARMS:
        r={}
        net=path("trace",arm).parents[1]/"src/guesser.bin"
        assert digest(net)==record(arm)
        for kind in ("dev","multi","general","direct"):
            ref,_=check(kind+"-R")
            d4,_=check(kind+"-D4",ref)
            tasks,cfg=check(kind+"-"+arm,ref)
            assert cfg["engine"]=="trace" and cfg["weights"]==arm
            assert len(tasks)==(40 if kind in ("dev","multi") else 48)
            r[kind]=dict(**stats(tasks),vs_R=comparison(ref,tasks),vs_D4=comparison(d4,tasks))
        td = [1+r[k]["vs_D4"][m]["gain"] for k in ("dev","multi") for m in ("decode","emitted")]
        charge = (2.868e9/(2.868e9+net.stat().st_size-30089704))**.5
        valid = (all(r[k]["vs_R"]["decode"]["gain"]>=-.01 for k in ("general","direct"))
                 and r["dev"]["vs_D4"]["decode"]["gain"]>=-.02
                 and all(r[k]["vs_R"]["decode"]["gain"]>.03 for k in ("dev","multi")))
        item=dict(sha256=record(arm), bytes=net.stat().st_size, eligible=valid, memory_factor=charge,
                  score=geometric_mean(td)*charge, measurements=r)
        rows[arm]=item
        print(arm,valid,round(item["score"],5),[round(v["decode_tps"],2) for v in r.values()],flush=True)
    choices=[k for k in FIRST if rows[k]["eligible"] and rows[k]["score"]>=1.005]
    best=max(choices,key=lambda k:rows[k]["score"]) if choices else "D4"
    print("Selected",best,flush=True)
    with dest.open("x") as f:
        json.dump(dict(selected=best,arms=rows),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["measure","freeze"])
    a=p.parse_args()
    if a.command=="measure":
        measurements()
    else:
        select()
