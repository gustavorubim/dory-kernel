"""Aggregate only complete post-freeze comparisons. Never used by training."""
import argparse
import json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent

SUMMARY = HERE / "validation.json"


def check(name, reference=None):
    from lab import digest
    from play import DATA, load, compare_task
    summary = json.loads((DATA / f"{name}.summary.json").read_text())
    config = json.loads((DATA / f"{name}.config.json").read_text())
    path = DATA / f"{name}.jsonl"
    assert digest(path) == summary["hash"]
    tasks = list(load(name))
    if reference is not None:
        for a,b in zip(reference, tasks, strict=True):
            compare_task(a,b)
    return tasks, config


def stats_one(name, reference=None):
    from stats import vectors
    tasks, cfg = check(name, reference)
    v = vectors(tasks)
    nt, npass, secs, wall, pre, prompt, nq, ttft = v.sum(axis=0)
    stats = dict(engine=cfg["engine"], weights=cfg["weights"], single_step=cfg["single"],
                 tasks=len(tasks), clipped=sum(t.get("clipped",False) for t in tasks),
                 requests=int(nq), prompt=int(prompt), tokens=int(nt+nq), decode=int(nt),
                 decode_tps=nt/secs, seconds=wall, prefill=pre, ttft_ms=ttft/nq*1000,
                 passes=int(npass), matched=reference is not None)
    if npass:
        stats["tpp"]=nt/npass
    return tasks, v, stats


def compare(names, refname):
    from paired import contrast
    data=json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    base, a, summary=stats_one(refname)
    data[refname]=summary
    for name in names:
        _, b, current = stats_one(name, base)
        current.update(reference=refname, paired=contrast(a,b))
        data[name]=current
        print(name, f"{current['decode_tps']:.2f} tok/s, {current['seconds']:.2f} s,"
              f" {current['tokens']} exact outputs, {current['paired']['decode']['gain']:+.2%} vs {refname}")
    SUMMARY.write_text(json.dumps(data,indent=2)+"\n")


def clean():
    """Generate a per-engine chart only after both complete pairs exist."""
    import matplotlib.pyplot as plt
    paths = [HERE / "pairs" / f"confirm-{e}.json" for e in ("cuda","asm")]
    rows=[json.loads(p.read_text()) for p in paths]
    number = [len(r["runs"][0]) for r in rows]
    assert all(r["decoded"]==rows[0]["decoded"] and r["tasks"]==40 for r in rows)
    ink, grey = "#14293d","#4e6172"
    colors = ["#386598","#097769"]
    plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":grey,"xtick.color":grey,
        "ytick.color":grey,"axes.edgecolor":"#dce4eb","axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.axisbelow":True})
    fig, axes = plt.subplots(1,2,figsize=(11.4,4.65),dpi=115)
    fig.subplots_adjust(left=.079,right=.969,top=.683,bottom=.236,wspace=.26)
    fig.text(.036,.89,"Dory V2   /   Independent agent tasks",size=17,weight="bold")
    fig.text(.036,.81, f"40 reserved tasks    •    {rows[0]['decoded']:,} tokens after prefill    •    "
             f"{number[0]} CUDA and {number[1]} ASM paired runs    •    No prefix cache",color=grey, size=10.5)
    labels=["CUDA 061", "ASM D029"]
    ax, bx = axes
    ax.set_title("Median decode tokens per second",loc="left",pad=13,weight="bold",size=11)
    data=np.asarray([r["median_tps"] for r in rows])
    for i, label in enumerate(["Frozen R","D4"]):
        bars=ax.bar(np.arange(2)+(i-.5)*.34,data[:,i],width=.31,label=label,color=colors[i])
        ax.bar_label(bars,fmt="%.1f",padding=4,weight="bold",color=colors[i])
    ax.set_xticks([0,1],labels)
    ax.set_ylim(0,1.32*data.max())
    ax.legend(ncol=2,frameon=False,loc="upper center",fontsize=9)
    bx.set_title("Gain in each matched run",loc="left",pad=13,weight="bold",size=11)
    for i, (label, row) in enumerate(zip(labels,rows)):
        a,b=np.array(row["runs"])
        gain=100*(b/a-1)
        idx=np.arange(1,len(a)+1)
        bx.plot(idx,gain,marker="o",label=label,color=colors[i],lw=2)
    bx.set_xticks(np.arange(1,max(number)+1))
    bx.set_xlim(.7,max(number)+.3)
    bx.set_xlabel("Run pair")
    bx.yaxis.set_major_formatter(plt.matplotlib.ticker.StrMethodFormatter("{x:.0f}%"))
    bx.margins(y=.38)
    bx.legend(loc="upper center",ncol=2,frameon=False,fontsize=9)
    for p in axes:
        p.grid(axis="y",color="#dce4eb")
        p.tick_params(length=0,pad=6)
    fig.text(.036,.056,"R and D4 ran in separate processes on the same RTX 4070. All generated tokens and stops matched the single-step reference.",
             color=grey, size=9.3)
    fig.savefig(HERE / "confirmation.png")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("names",nargs="*")
    args=parser.parse_args()
    if args.reference=="chart":
        clean()
    else:
        compare(args.names,args.reference)
