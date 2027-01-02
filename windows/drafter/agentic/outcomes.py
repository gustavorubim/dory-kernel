"""Rebuild the D4 outcomes figure from committed aggregates only."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
NAVY, DIM, GREEN, BLUE = "#142d42", "#455f72", "#00796c", "#236299"


def load(path):
    return json.loads((HERE / (path+".json")).read_text(encoding="utf-8"))


def rows():
    for title, tag in (("Tool tasks · CUDA 061", "confirm-cuda"),
                       ("Tool tasks · ASM D029", "confirm-asm"),
                       ("Other tool workflows · CUDA", "transfer"),
                       ("Ordinary · reasoning", "ordinary-general"),
                       ("Ordinary · direct", "ordinary-direct")):
        if tag == "transfer":
            item = load("transfer")["groups"]["all"]
            tps = item["tps"]
        else:
            item = load("pairs/"+tag)
            tps = item["median_tps"]
        yield title, tps, item["decode"]["gain"], item["decode"]["interval"]


def chart():
    fig = plt.figure(figsize=(11,5), facecolor="white")
    fig.text(.032,.914,"D4 decode speed on the same requests",fontsize=18,weight="bold",color=NAVY)
    fig.text(.032,.846,"D4 versus again2. Points use per-task median times. Bars show 95% intervals from resampling whole tasks.",fontsize=11,color=DIM)
    ax = fig.add_axes([.525,.302,.42,.45])
    ax.axvline(0, color=DIM, lw=1.25)
    ax.set(xlim=(-3.5,29),ylim=(-.5,4.5),yticks=[],xticks=[0,5,10,15,20,25])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d8e2eb", lw=.8)
    ax.tick_params(axis="x",length=0,pad=5,labelcolor=DIM)
    for x, text, align in ((.032,"Workload","left"),(.343,"again2","right"),(.431,"D4","right"),(.525,"Change in decode tokens per second","left")):
        fig.text(x,.774,text,weight="bold",fontsize=10,color=DIM,ha=align)
    for i,(title, rates, value, (lo,hi)) in enumerate(rows()):
        c = GREEN if i < 3 else BLUE
        top = .707-.09*i
        fig.text(.032,top,title,ha="left",va="center",color=NAVY,fontsize=11)
        for x,r in zip([.343,.431],rates):
            fig.text(x,top,f"{r:.2f}",ha="right",va="center",color=NAVY,fontsize=11)
        y = 4-i
        ax.plot([lo*100,hi*100],[y,y],color=c,lw=2.4)
        ax.scatter([100*value],[y],c=c,s=48,zorder=5)
        ax.text(hi*100+0.8,y,f"{value:+.2%}",color=c,va="center",fontsize=10,weight="bold",clip_on=False)
    port = load("pairs/repeat1")
    (a,b) = [m["decode"] for m in port["medians"]]
    fig.text(.032,.155,f"Four original speed prompts on the archived 063 port     {a:.2f}  →  {b:.2f} tok/s     "
                     f"({port['median_paired_decode']:+.2%} median paired change)",color=NAVY,fontsize=10.5,weight="bold")
    fig.text(.032,.081,"Rates are medians of five runs per arm, except for the 20 other workflows (one pair). Intervals show task variation.",color=DIM,fontsize=9.5)
    fig.text(.032,.038,"40 simulated tool tasks on both engines. Ordinary tests used CUDA and the same 48 questions in each mode. All tokens matched.",color=DIM,fontsize=9.5)
    fig.savefig(HERE/"outcomes.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    chart()
