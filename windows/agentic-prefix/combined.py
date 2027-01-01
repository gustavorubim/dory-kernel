"""Compare prompt and decode times on identical requests with and without prefix reuse."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from report import HERE, arm, NAVY, DIM, BLUE, GREEN
from build import ROOT

STUDY = ROOT / "worktrees/win-drafter-agentic/windows/drafter/agentic"
OUT = HERE / "combined.json"


def result(engine, source, base):
    from validation import stats_one
    pairs = json.loads((STUDY / "pairs" / f"confirm-{engine}.json").read_text())
    cached, tasks = arm(f"confirm-cache-{engine}")
    assert cached["target"] == engine and cached["mode"] == "on" and cached["live"]
    assert cached["source"] == source and cached["weights"] == "D4"
    for rec, ref in zip(tasks, base, strict=True):
        assert rec["id"] == ref["id"]
        for i,(r,q) in enumerate(zip(rec["requests"], ref["requests"], strict=True)):
            assert r["prompt"] == len(q["prompt"]) and r["tokens"] == len(q["out"])
            assert i > 0 or not r["reused"]
    assert sum(r["reused"] for t in tasks for r in t["requests"]) == cached["reused"]
    comparable = []
    for weights, runs in zip(("R","D4"),pairs["arms"],strict=True):
        metrics = []
        for name in runs:
            _, _, m = stats_one(name, base)
            assert m["engine"] == engine and m["weights"] == weights
            assert m["requests"] == cached["requests"] and m["prompt"] == cached["prompt"]
            assert m["decode"] == cached["decoded"] and m["tasks"] == cached["tasks"]
            metrics.append(dict(seconds=m["seconds"], prefill=m["prefill"], ttft_ms=m["ttft_ms"]))
        comparable.append(dict(weights=weights, cache=False, runs=metrics,
                               **{k:float(np.median([v[k] for v in metrics])) for k in metrics[0]}))
    comparable.append(dict(weights="D4", cache=True, seconds=cached["service"],
                           prefill=cached["prefill"], ttft_ms=cached["ttft"]*1000))
    a,b,c = comparable
    return dict(engine=engine, repeats=len(a["runs"]), arms=comparable, cached=cached,
                cache_seconds_saved=b["seconds"]-c["seconds"],
                cache_time_reduction=1-c["seconds"]/b["seconds"],
                both_time_reduction=1-c["seconds"]/a["seconds"])


def collect():
    sys.path.insert(0, str(STUDY))
    from validation import stats_one
    source = "confirm-greedy"
    base, _, meta = stats_one(source)
    assert meta["single_step"] and len(base) == 40
    results = [result(engine,source,base) for engine in ("cuda","asm")]
    assert len(set(x["cached"]["reused"] for x in results)) == 1
    return dict(reference=source, tasks=len(base), requests=meta["requests"], outputs=meta["tokens"],
                prompt=meta["prompt"], results=results)


def draw(data):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"text.color":NAVY,"axes.labelcolor":DIM,"xtick.color":DIM,
        "ytick.color":DIM,"axes.edgecolor":"#dce4eb","axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.axisbelow":True})
    fig, (ax,bx) = plt.subplots(1,2,figsize=(11.5,5.55),dpi=115,gridspec_kw={"width_ratios":[1.65,1]})
    fig.subplots_adjust(left=.181,right=.973,top=.746,bottom=.238,wspace=.21)
    meta=data["results"][0]["cached"]
    fig.text(.033,.903,"Dory V2   /   D4 and the multi-turn cache",size=17,weight="bold")
    fig.text(.034,.828,f'{data["tasks"]} reserved tasks    •    {data["requests"]} requests    •    '
             f'{meta["reused"]:,} of {data["prompt"]:,} input tokens reused    •    Identical outputs',color=DIM,size=10.5)
    ax.set_title("Total request time, seconds",loc="left",size=11,weight="bold",pad=12)
    bx.set_title("Mean wait for first token, ms",loc="left",size=11,weight="bold",pad=12)
    labels, ticks, times, first = [], [], [], []
    for block, e in enumerate(data["results"]):
        for j, v in enumerate(e["arms"]):
            y=6-block*3.6-j
            ticks.append(y)
            labels.append((["CUDA 061", "ASM D029"][block]+"   /   R") if j==0 else ["","D4","D4 + cache"][j])
            s, p, ms = v["seconds"], v["prefill"], v["ttft_ms"]
            times.append(s)
            first.append(ms)
            ax.barh(y,p,height=.64,color=BLUE,label="Reading prompts" if not j and not block else None)
            ax.barh(y,s-p,left=p,height=.64,color=GREEN,label="Remaining request time" if not j and not block else None)
            ax.text(p/2,y,f"{p:.1f}",ha="center",va="center",weight="bold",color="white",size=9)
            ax.text(s+3,y,f"{s:.1f}",va="center",weight="bold")
            bx.barh(y,ms,height=.64,color=BLUE)
            bx.text(ms+6,y,f"{ms:.0f}",va="center",weight="bold")
    ax.set_yticks(ticks,labels)
    bx.set_yticks([])
    for panel, values in [(ax,times),(bx,first)]:
        panel.set_ylim(-.3,6.7)
        panel.set_xlim(0,max(values)*1.17)
        panel.grid(axis="x",color="#e4eaf0")
        panel.axhline(3.2,color="#e4eaf0")
        panel.tick_params(length=0,pad=6)
    ax.legend(loc="lower center",bbox_to_anchor=(.43,-.293),frameon=False,ncol=2,fontsize=9)
    n,m=[e["repeats"] for e in data["results"]]
    fig.text(.034,.054,f'Uncached medians from {n} CUDA and {m} ASM runs per drafter. One cached run per engine. Tool handling excluded.',size=9.6,color=DIM)
    fig.savefig(HERE / "combined.png")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--collect",action="store_true")
    if p.parse_args().collect:
        data=collect()
        OUT.write_text(json.dumps(data,indent=2)+"\n")
        for e in data["results"]:
            print(e["engine"],e["repeats"],[round(v["seconds"],2) for v in e["arms"]],
                  [round(v["ttft_ms"]) for v in e["arms"]], e["cached"]["hits"],e["cached"]["peak_bytes"])
    else:
        draw(json.loads(OUT.read_text()))
