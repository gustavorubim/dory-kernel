"""Matched training continuations on newly generated text, followed by development-only evaluation."""
import argparse
import json
import time
import numpy as np
from common import NIGHT,HERE,LAB,RUNS,digest,remaining
from lab import BASE, train
from play import cool
from stage import stage
from untied import EXPANDED, BUILDER, initial, export as export_different
from checkpoint import export as export_shared
from replay_policy import run as replay


def ready():
    if remaining()<4800:
        raise TimeoutError("Keep the integration window free")
    meta=json.loads((HERE/"teacher.json").read_text())
    assert meta["prompts"]==4800
    assert digest(NIGHT/"new.tokens")==meta["tokens_sha256"]
    assert (NIGHT/"new.states4").stat().st_size==meta["rows"]*4608
    assert digest(BASE.with_suffix(".net"))=="1d8ca5a350e1ec7b19889aa355245aabe517f12ee2243614375a0100d5d7c23e"
    assert digest(EXPANDED.with_suffix(".net"))=="aba96a6824c1b1ec50ef89f29012794045ac4a348a7d527c91ee4092094198bc"
    assert (LAB/BUILDER/"study.exe").is_file()
    cool()


def curve(name,steps):
    stem=RUNS/name
    logs=[json.loads(t) for t in stem.with_suffix(".jsonl").read_text().splitlines()]
    assert logs[-1]["what"]=="held" and max(r["step"] for r in logs)==steps
    assert not stem.with_suffix(".report").exists()
    assert len(logs[-1]["tests"])==3
    return logs


def fit(arm,seed,smoke=False):
    ready()
    untied=arm=="U"
    name=("test" if smoke else "")+arm
    train(name,seed,extra=[NIGHT/"new"],base=EXPANDED if untied else BASE,
          variant=BUILDER,steps=24 if smoke else 10000,options=("--untied","1") if untied else ())
    records=curve(name+str(seed),24 if smoke else 10000)
    print(name+str(seed),records[-1]["seconds"],"seconds",flush=True)


def smoke():
    initial()
    for arm in ("E","U"):
        fit(arm,4,True)
    a,b=[(RUNS/f"test{k}4.log").read_text().splitlines() for k in ("E","U")]
    # The shared and expanded networks must agree on all initial calibration panels.
    assert a[0]==b[0] and a[2]==b[2] and "words per pass" in a[2]
    print(a[0],a[1],b[1],a[2],flush=True)


def finish(name):
    rec=curve(name,10000)
    if name.startswith(("U","J")):
        export_different(name)
        for engine in ("trace","cuda","asm"):
            stage(engine,name)
    else:
        export_shared(name)
    result,points=replay(name)
    control,ref=replay("again2")
    assert np.array_equal(points,ref)
    timings=[dict(step=r["step"],seconds=r["seconds"],tokens_per_pass=[t["most"] for t in r["tests"]])
             for r in rec if r["what"]=="step"]
    prefix=RUNS/name
    row=dict(name=name,seconds=rec[-1]["seconds"],net=digest(prefix.with_suffix(".net")),
             exported=digest(prefix.with_suffix(".bin")),bytes=prefix.with_suffix(".bin").stat().st_size,
             calibration=result,vs_R=result["estimated_tps"]/control["estimated_tps"]-1,curve=timings)
    with (HERE/f"{name}.json").open("x") as file:
        json.dump(row,file,indent=2)
        file.write("\n")
    print(name,result["estimated_tps"],result["tpp"],row["vs_R"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["smoke","fit","finish"])
    p.add_argument("arm",choices=["E","U"],nargs="?")
    p.add_argument("--seed",type=int,default=4)
    a=p.parse_args()
    if a.action=="smoke":
        smoke()
    else:
        assert a.arm
        if a.action=="fit":
            fit(a.arm,a.seed)
        finish(a.arm+str(a.seed))
