"""Make a small, reproducible report from paired agent task timings."""
import argparse
import json
from pathlib import Path
import numpy as np
from build import HERE, LAB

OUT = LAB / "cache"
NAVY, DIM, BLUE, GREEN, ORANGE = "#182d43", "#53677a", "#2d649b", "#097769", "#b15424"


def arm(name):
    summary = json.loads((OUT / f"{name}.json").read_text())
    records = [json.loads(line) for line in (OUT / f"{name}.jsonl").read_text().splitlines()]
    r = [row for task in records for row in task["requests"]]
    assert len(records) == summary["tasks"]
    summary.update(requests=len(r), ttft=float(np.mean([v["ttft"] for v in r])),
                   decode=summary["service"]-summary["prefill"], peak_bytes=max(v["bytes"] for v in r),
                   first_requests=sum(x["requests"][0]["seconds"] for x in records),
                   later_requests=sum(v["seconds"] for t in records for v in t["requests"][1:]),
                   first_prompt_s=sum(t["requests"][0]["prefill"] for t in records),
                   later_prompt_s=sum(v["prefill"] for t in records for v in t["requests"][1:]),
                   hits=sum(v["reused"] > 0 for v in r))
    return summary, records


def paired(a, b):
    rng = np.random.default_rng(71983)
    ix = rng.integers(0, len(a), size=(10000, len(a)))
    return dict(speedup=float(a.sum()/b.sum()),
                saved=float(1-b.sum()/a.sum()),
                ci95=np.quantile(a[ix].sum(1)/b[ix].sum(1), [.025,.975]).tolist(),
                faster=int((a>b).sum()))


def aggregate(names):
    a, b = [], []
    pairs = []
    for control, cache in zip(names[::2], names[1::2], strict=True):
        cold, before = arm(control)
        hot, after = arm(cache)
        for k in ["source","weights","tasks","requests","prompt","decoded","live"]:
            assert cold[k] == hot[k], k
        assert cold["mode"] in ("off","control") and hot["mode"] == "on"
        assert cold.get("target","cuda") == hot.get("target","cuda")
        assert [r["id"] for r in before] == [r["id"] for r in after]
        for records, array in [(before, a), (after, b)]:
            array.append([r["elapsed"] for r in records])
        pairs.append(dict(before=cold,after=hot))
    x, y = np.array(a), np.array(b)
    medians = [{key: float(np.median([z[arm][key] for z in pairs]))
                for key in ["total","prefill","decode","decode_tps","ttft","first_requests","later_requests"]}
               for arm in ["before","after"]]
    return dict(names=names, pairs=pairs, medians=medians, matched=paired(x.mean(0),y.mean(0)),
                speedups=(x.sum(1)/y.sum(1)).tolist())


def chart(report, dest):
    from matplotlib import pyplot as plt
    a,b = report["medians"]
    meta = report["pairs"][0]["after"]
    plt.rcParams.update({"font.size": 10, "text.color": NAVY, "axes.labelcolor": DIM, "xtick.color": DIM,
                         "ytick.color": DIM, "axes.edgecolor": "#dce4eb", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True})
    fig, (ax, bx) = plt.subplots(1,2,figsize=(11.4,4.55),dpi=115,gridspec_kw={"width_ratios": [1.5,1]})
    fig.subplots_adjust(left=.103,right=.97,bottom=.273,top=.686,wspace=.30)
    fig.text(.032,.892,"Dory V2   /   Multi-turn prefix cache",weight="bold",fontsize=17)
    typ = "live tool tasks" if meta["live"] else "replayed tasks"
    count = len(report["pairs"])
    engine = "D029 GPU" if meta.get("target") == "asm" else "CUDA 061"
    fig.text(.033,.816,f'{engine}    •    {meta["weights"]} weights    •    {meta["tasks"]} {typ}    •    '
             f'{meta["requests"]} requests    •    {count} paired run{"s" if count > 1 else ""}',color=DIM,fontsize=10.5)
    ax.set_title("Seconds for all tasks",loc="left",pad=12,size=11,weight="bold")
    ax.set_yticks([1,0], ["Cold", "Cached"])
    ax.set_ylim(-.48,1.57)
    ax.set_xlim(0, max(a["total"],b["total"])*1.21)
    ax.grid(axis="x",color="#e4eaf0")
    for j,c in enumerate([a,b]):
        ax.barh(1-j, c["prefill"],height=.47,color=BLUE,label="Reading" if not j else None)
        ax.barh(1-j,c["total"]-c["prefill"],left=c["prefill"],height=.47,color=GREEN,label="Writing and tool handling" if not j else None)
        ax.text(c["prefill"]/2,1-j,f'{c["prefill"]:.1f}',ha="center",va="center",color="white",weight="bold")
        ax.text((c["total"]+c["prefill"])/2,1-j,f'{c["total"]-c["prefill"]:.1f}',ha="center",va="center",color="white",weight="bold")
        ax.text(c["total"]*1.02,1-j,f'{c["total"]:.1f}',va="center",weight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(.44,-.40),frameon=False, ncol=2,fontsize=9)
    bx.set_title("Mean time to first token, ms",loc="left",pad=12,size=11,weight="bold")
    vals = [1000*c["ttft"] for c in [a,b]]
    bx.set_ylim(0,max(vals)*1.25)
    bx.set_xlim(-.6,1.6)
    bx.grid(axis="y",color="#e4eaf0")
    bx.bar([0,1],vals,width=.53,color=BLUE)
    bx.set_xticks([0,1],["Cold","Cached"])
    for i, val in enumerate(vals):
        bx.annotate(f"{val:.0f}",xy=(i,val),xytext=(0,6),textcoords="offset points",ha="center",weight="bold")
    for p in [ax,bx]:
        p.tick_params(length=0,pad=6)
    m=report["matched"]
    fig.text(.033,.044,f'{m["speedup"]:.2f}× end-to-end speed   •   {meta["reused"]/meta["prompt"]:.1%} of input tokens reused   •   '
             f'{m["faster"]}/{meta["tasks"]} tasks faster   •   Outputs matched the reference.',color=DIM,fontsize=10)
    fig.savefig(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    dest = HERE / args.dest
    if args.names:
        obj=aggregate(args.names)
        dest.with_suffix(".json").write_text(json.dumps(obj,indent=2)+"\n")
    else:
        obj=json.loads(dest.with_suffix(".json").read_text())
    print(obj["medians"],obj["matched"])
    chart(obj,dest.with_suffix(".png"))
