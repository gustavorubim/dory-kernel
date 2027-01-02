"""Draw only measured study records. Forecast cost and observed decode stay separate."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent/"agentic"
NAVY, DIM, LINE = "#17334a","#425c72","#dbe4ea"
E, U, F, G, J = "#3373a4","#00836d","#bd602e","#8355a5","#9f325d"
COLORS = {"E":E,"U":U,"F":F,"G":G,"J":J,"I":"#0f889e","H":"#8a703d"}
NAMES = {"E4":"E4 · Shared weights","U4":"U4 · By position","F4":"F4 · Tools + text",
         "G4":"G4 · First guess","J4":"J4 · Tools by position",
         "I4":"I4 · Varied tools","E5":"E5 · Second seed","U5":"U5 · Second seed",
         "H4":"H4 · Tool average","H5":"H5 · Text average",
         "F5":"F5 · Tools, seed 5","I5":"I5 · Varied, seed 5"}


def data(p):
    return json.loads(p.read_text())


def style(ax, axis="y"):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color=LINE,lw=.7)
    ax.tick_params(length=0,labelsize=9,pad=5,colors=DIM)


def training():
    arms = {k:data(HERE/f"{k}.json") for k in NAMES if (HERE/f"{k}.json").exists()}
    ref = data(AGENT/"ordinary.json")["again2"]
    fig = plt.figure(figsize=(11,6.0))
    fig.text(.036,.915,"Seven-guess drafter training",fontsize=19,weight="bold",color=NAVY)
    fig.text(.036,.848,"Same 458 calibration windows. Only completed networks are included.",fontsize=11,color=DIM)
    ax = fig.add_axes([.065,.235,.36,.475])
    bx = fig.add_axes([.67,.235,.245,.475])
    for a in (ax,bx):
        style(a,"y" if a is ax else "x")
    fig.text(.036,.762,"Emitted tokens per pass at seed 4",fontsize=11,weight="bold",color=NAVY)
    fig.text(.508,.762,"Predicted decode change from again2",fontsize=11,weight="bold",color=NAVY)
    low,high=-.6,.7
    for i,(k,d) in enumerate(arms.items()):
        c = COLORS[k[0]]
        curve = d.get("curve",[])
        if curve and k.endswith("4"):
            ax.plot([s["step"]/1000 for s in curve],[np.mean(s["tokens_per_pass"]) for s in curve],
                    color=c,lw=2.1,label=k,linestyle="--" if k in ("G4","J4") else "-")
        gain = d["vs_R"]*100
        low,high=min(low,gain-.65),max(high,gain+.65)
        pos=len(arms)-i-1
        bx.barh(pos,gain,color=c,height=.54)
        bx.text(gain+(.05 if gain>=0 else -.05),pos,f"{gain:+.2f}%",color=c,weight="bold",
                va="center",ha="left" if gain>=0 else "right",fontsize=9)
    ax.set_xlabel("Thousands of updates",fontsize=10,color=DIM)
    ax.set_xticks([0,2,4,6,8,10])
    ax.legend(ncol=3,fontsize=9,frameon=False,loc="lower right")
    bx.set_yticks(range(len(arms)),[NAMES[k] for k in reversed(arms)])
    bx.set_xlim(low,high)
    bx.axvline(0,color=DIM,lw=1)
    bx.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=100,decimals=1))
    bx.set_xlabel("Fixed verification costs",fontsize=10,color=DIM)
    fig.text(.036,.078,"Left uses the trainer's calibration with seven guesses. Right replays the deployed conditional policy using 055 costs.",fontsize=9.5,color=DIM)
    fig.text(.036,.035,f"The reference estimate is {ref['estimated_tps']:.2f} tokens/s. These estimates exclude additional memory traffic from larger networks.",fontsize=9.5,color=DIM)
    fig.savefig(HERE/"training.png",dpi=145)
    plt.close(fig)


def live():
    arms={k:data(HERE/f"live-{k}.json")["workloads"] for k in NAMES if (HERE/f"live-{k}.json").exists()}
    if not arms:
        return
    baseline = data(AGENT/"measurements.json")
    labels = ["again2","D4",*arms]
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.3+.325*len(labels)))
    fig.subplots_adjust(top=.74,bottom=.25,left=.085,right=.95,wspace=.28)
    fig.text(.033,.902,"Live decode on development tasks",weight="bold",color=NAVY,fontsize=18)
    fig.text(.033,.824,"One trace per network. Rates exclude prompt processing and the first output token.",fontsize=10.5,color=DIM)
    for i,(ax,kind,title) in enumerate(zip(axes,("dev","general","direct"),("40 tool tasks","48 reasoning answers","48 direct answers"))):
        style(ax,"x")
        values = [baseline[kind+"-"+k]["decode_tps"] for k in ("R","D4")]+[d[kind]["candidate"]["decode_tps"] for d in arms.values()]
        colors = [DIM,NAVY]+[COLORS[k[0]] for k in arms]
        ax.set_title(title,fontsize=10.5,fontweight="bold",color=NAVY,pad=11)
        ax.set_yticks(range(len(labels)),labels if i==0 else [""]*len(labels))
        ax.set_xlim(0,max(values)*1.2)
        ax.invert_yaxis()
        for j,(v,c) in enumerate(zip(values,colors)):
            ax.barh(j,v,height=.64,color=c)
            ax.text(v+4,j,f"{v:.1f}",fontsize=9,va="center",color=NAVY)
        ax.set_xlabel("Decode tokens/s",color=DIM,fontsize=10)
    fig.text(.033,.055,"CUDA 061 with instrumentation. All output IDs and stops matched. Use the clean paired measurements for promotion decisions.",fontsize=9.5,color=DIM)
    fig.savefig(HERE/"live.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    training()
    live()
