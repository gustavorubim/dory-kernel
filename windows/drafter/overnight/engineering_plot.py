"""Independent engineering benchmarks, showing time to first token separately from decode."""
from chart import HERE, NAVY, DIM, LINE, style, data, plt

KEYS=("cuda064","asm")
LABELS=("CUDA 064","ASM D029")
TEAL,GRAY,OLD="#007b67","#506b81","#91aabb"


def side(ax,rows,colors,names,limit,unit):
    style(ax,"x")
    ax.set_xlim(0,limit)
    ax.set_ylim(-.45,7.28)
    ax.set_yticks([])
    for label,series,y in zip(LABELS,rows,(6.72,2.87)):
        ax.text(0,y,label,color=NAVY,size=10,weight="bold",va="center")
        for i,(name,v,c) in enumerate(zip(names,series,colors)):
            h=y-.82-i*(.84 if len(names)==3 else 1.06)
            ax.barh(h,v,height=.58 if len(names)==3 else .76,color=c)
            ax.text(5,h,name,color="white" if c!=OLD else NAVY,weight="bold",size=9.3,va="center")
            ax.text(v+limit*.015,h,f"{v:.1f}",color=NAVY,weight="bold",size=9.5,va="center")
    ax.set_xlabel(unit,size=10,labelpad=6,color=DIM)


def plot():
    agents=[data(HERE/f"review-{k}-agent.json") for k in KEYS]
    cache=[data(HERE/f"review-cache-{k}.json") for k in KEYS]
    assert all(r["stable"] and r["different_outputs"]==0 and r["tasks"]==40 for r in [*agents,*cache])
    decode=[[row["controls"][k]["median"] for k in ("R","D4","I4")] for row in agents]
    delay=[[row["median"][k]["followup_ttft_ms"] for k in ("control","on")] for row in cache]
    fig=plt.figure(figsize=(11.2,5.95))
    fig.text(.044,.9,"Drafter and cache results on engineering tasks",fontsize=18.2,weight="bold",color=NAVY)
    fig.text(.045,.830,"40 simulated conversations   ·   181 requests   ·   35,196 output tokens per run   ·   RTX 4070",
             color=DIM,fontsize=11)
    fig.text(.045,.736,"Decode by drafter",fontsize=12.5,weight="bold",color=NAVY)
    fig.text(.540,.736,"Follow-up time to first token with I4",fontsize=12.5,weight="bold",color=NAVY)
    side(fig.add_axes([.046,.246,.409,.46]),decode,[GRAY,OLD,TEAL],
         ["again2","D4","I4"],318,"Tokens per second")
    side(fig.add_axes([.541,.246,.411,.46]),delay,[GRAY,TEAL],
         ["No cache","Cache"],500,"Milliseconds")
    fig.text(.045,.101,"Each bar shows the median of five runs. Decode excludes prefill and the first token of each reply.",
             color=DIM,size=9.6)
    fig.text(.045,.053,"The cache comparison uses the same drafter on both sides. Latency is averaged over 141 follow-up requests per run.",
             color=DIM,size=9.6)
    fig.savefig(HERE/"engineering.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    plot()
