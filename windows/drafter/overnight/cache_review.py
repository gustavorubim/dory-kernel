"""Measure full conversation time against the same weights on a clean executable."""
import argparse
import json
import statistics as st
import sys
import numpy as np
from common import HERE, digest, remaining

# Use the integrated launchers in this checkout, including the pinned 064 build.
sys.path.insert(0,str(HERE.parents[1]/"agentic-prefix"))
from reporting import frozen, check, Review, verify
from panels import record
from stats import bootstrap
from stage import path

import compare
from build import PREFIX

SOURCE="review-agent-greedy"
MODES=("control","on")


def checked(target, name, mode, rows, weights):
    meta=json.loads((compare.RESULTS/f"{name}.json").read_text())
    assert (meta["mode"],meta["live"],meta["source"])==(mode,False,SOURCE)
    assert (meta["target"],meta["weights"],meta["tasks"])==(target,weights,len(rows))
    tasks=[json.loads(line) for line in (compare.RESULTS/f"{name}.jsonl").read_text().splitlines()]
    counters=dict(prompt=0,reused=0,decoded=0,requests=0)
    matrix=[]
    peak=hits=0
    for old,new in zip(rows,tasks,strict=True):
        assert old["id"]==new["id"]
        prior=[]
        steps=new["requests"]
        for a,b in zip(old["requests"],steps,strict=True):
            prompt=a["prompt"]
            reused=compare.reuse(prior,prompt) if mode=="on" else 0
            assert b["reused"]==reused and b["prompt"]==len(prompt) and b["tokens"]==len(a["out"])
            assert b["prompt"]+b["tokens"]<=4096
            assert 0<b["prefill"]<b["seconds"] and 0<b["ttft"]<=b["seconds"]
            peak=max(peak,b["bytes"])
            hits+=int(reused>0)
            prior=prompt
            counters["prompt"]+=len(prompt)
            counters["decoded"]+=b["tokens"]-1
            counters["requests"]+=1
            counters["reused"]+=reused
        matrix.append([new["elapsed"],*(sum(x[k] for x in steps) for k in ("seconds","prefill","ttft")),
                       sum(x["ttft"] for x in steps[1:])])
    times=np.array(matrix)
    total,service,prefill,ttft,follow=times.sum(axis=0)
    assert np.allclose([total,service,prefill],[meta[k] for k in ("total","service","prefill")],rtol=1e-10)
    assert all(counters[k]==meta[k] for k in ("prompt","decoded","reused"))
    assert (mode=="on")==(peak>0)
    counters.update(peak_bytes=peak,hits=hits,elapsed=total,service=service,prefill=prefill,
                    mean_ttft_ms=1000*ttft/counters["requests"],
                    followup_ttft_ms=1000*follow/(counters["requests"]-len(rows)),
                    decode_tps=meta["decode_tps"])
    return times,counters


def summarize(runs,raw):
    def series(mode,k):
        return [r[mode][k] for r in runs]
    def spread(values):
        return (max(values)-min(values))/st.median(values)
    def typical(mode):
        return {k:st.median(series(mode,k)) for k in runs[0][mode]}
    a,b=[np.median(np.stack(raw[m]),axis=0) for m in MODES]
    labels=("elapsed","service","prefill","ttft","followup_ttft")
    paired=[1-r["on"]["elapsed"]/r["control"]["elapsed"] for r in runs]
    noise={k:spread(series("control",k)) for k in ("elapsed","decode_tps")}
    return dict(repeats=len(runs),median={m:typical(m) for m in MODES},runs=runs,
                paired_time_saved=float(st.median(paired)),faster=sum(int(r>0) for r in paired),
                task_speedup={k:bootstrap(a[:,i],b[:,i]) for i,k in enumerate(labels)},
                control_spread=noise,stable=bool(max(noise.values())<=.05))


def run(target,repeats):
    weights=frozen()
    rows,cfg=check(SOURCE)
    assert cfg["single"] and len(rows)==40
    calls=verify(rows,Review,"review")
    identity={}
    for variant in (target,PREFIX[target]):
        exe=path(variant,weights)
        assert digest(exe.parents[1]/"src/guesser.bin")==record(weights)
        identity[variant]=digest(exe)
    if target=="cuda064":
        from current import BINARY
        assert identity[target]==BINARY
    edge=json.loads((compare.RESULTS/f"review-edge-{target}-{weights}.json").read_text())
    assert edge["mismatches"]==0 and edge["target"]==target and edge["weights"]==weights
    assert edge["requests"]>=56 and edge["tokens"]>0
    label=f"review-cache-{target}"
    result=HERE/(label+".json")
    runs=[]
    raw={mode:[] for mode in MODES}
    for i in range(repeats):
        row={}
        for mode in MODES[::(-1 if i%2 else 1)]:
            name=f"{label}-{i}-{mode}"
            if not (compare.RESULTS/(name+".json")).exists():
                if remaining()<1800:
                    raise TimeoutError("Leave time to finish")
                compare.duel(name,SOURCE,weights,mode,0,False,target)
            array,row[mode]=checked(target,name,mode,rows,weights)
            raw[mode].append(array)
        runs.append(row)
        print(target,i+1,[round(row[m]["elapsed"],2) for m in MODES],flush=True)
    info=summarize(runs,raw)
    info.update(target=target,weights=weights,sha256=record(weights),exe=identity,
                tasks=len(rows),calls=calls,source=SOURCE,different_outputs=0,edges=edge)
    encoded=json.dumps(info,indent=2,allow_nan=False)
    if not result.exists():
        with result.open("x") as f:
            f.write(encoded+"\n")
    else:
        assert json.loads(result.read_text())==json.loads(encoded)
    print("Control spread",info["control_spread"],"median saved",info["paired_time_saved"],flush=True)
    if not info["stable"]:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("target",choices=list(PREFIX))
    p.add_argument("--pairs",type=int,default=5,choices=[3,5])
    a=p.parse_args()
    run(a.target,a.pairs)
