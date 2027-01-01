"""Summarize the frozen out-of-template test, keeping all turns of a task together."""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "transfer.json"
LABELS = {"all": "All workflows", "complete": "Uncapped only", "calendar": "Rescheduling",
          "mock_editor": "Edit and undo", "picking": "Inventory", "energy": "Meter readings"}


def collect():
    from validation import stats_one
    from stats import bootstrap
    base, x, a = stats_one("transfer-R")
    _, y, b = stats_one("transfer-D4", base)
    assert len(base) == 20 and a["engine"] == b["engine"] == "cuda"
    assert {t["family"] for t in base} == set(list(LABELS)[2:])
    groups = {}
    for name in LABELS:
        use = [name == "all" or (name == "complete" and not t["clipped"]) or t["family"] == name for t in base]
        before, after = x[use], y[use]
        assert np.array_equal(before[:, 0], after[:, 0])
        groups[name] = dict(tasks=len(before), clipped=sum(t["clipped"] for t,u in zip(base,use) if u),
                            decoded=int(before[:,0].sum()), tps=[v[:,0].sum()/v[:,2].sum() for v in (before,after)],
                            decode=bootstrap(before[:,2],after[:,2]), service=bootstrap(before[:,3],after[:,3]))
    return dict(control=a, trial=b, groups=groups)


def chart(data):
    import matplotlib.pyplot as plt
    ink, dim, teal, blue = "#14293d", "#4e6172", "#097769", "#386598"
    plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":dim,"xtick.color":dim,
        "ytick.color":dim,"axes.edgecolor":"#dce4eb","axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.axisbelow":True})
    fig, ax = plt.subplots(figsize=(10.4,4.7),dpi=115)
    fig.subplots_adjust(left=.20,right=.796,top=.74,bottom=.23)
    fig.text(.037,.89,"Dory V2   /   Different tool workflows",weight="bold",size=17)
    fig.text(.038,.805,"Clean CUDA 061   •   One live pair   •   Gain in decode speed with D4 versus frozen R",color=dim,size=10.5)
    rows = data["groups"]
    labels = []
    for i,(key,label) in enumerate(LABELS.items()):
        y=5-i
        row=rows[key]
        a,b=np.array(row["decode"]["interval"])*100
        gain=100*row["decode"]["gain"]
        color=teal if i<2 else blue
        ax.plot([a,b],[y,y],lw=2.25,color=color,solid_capstyle="round")
        ax.scatter([gain],[y],s=65,color=color,zorder=3,edgecolor="white")
        ax.text(1.033,y,f"{gain:+.1f}%",transform=ax.get_yaxis_transform(),va="center",weight="bold",color=color)
        ax.text(1.17,y,f'{row["decode"]["wins"]}/{row["tasks"]} faster',transform=ax.get_yaxis_transform(),va="center",color=dim,fontsize=9.5)
        labels.append(label)
    ax.set_yticks(range(5,-1,-1),labels)
    ax.axvline(0,color=dim,lw=1)
    ax.axhline(3.5,color="#dce4eb",lw=1)
    ax.set_xlim(-6,20)
    ax.set_ylim(-.5,5.5)
    ax.set_xticks(range(-5,21,5))
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.StrMethodFormatter("{x:.0f}%"))
    ax.grid(axis="x",color="#e4eaf0")
    ax.tick_params(length=0,pad=7)
    fig.text(.038,.091,"Lines span 95% intervals from resampling whole tasks. Each family has only five examples.",color=dim,size=9.6)
    fig.text(.038,.039,"Six capped tasks stay in the full result. All generated tokens, stops, calls, tool results and final states matched.",color=dim,size=9.6)
    fig.savefig(HERE / "transfer.png")


if __name__ == "__main__":
    if "--collect" in sys.argv:
        OUT.write_text(json.dumps(collect(),indent=2)+"\n")
    else:
        chart(json.loads(OUT.read_text()))
