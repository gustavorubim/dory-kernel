"""Plot per-conversation rates, without mixing prompt families or weighting by answer length."""
from chart import HERE, NAVY, DIM, LINE, style, data, plt, np


def spread(fig,rect,records,title):
    ax=fig.add_axes(rect)
    style(ax,"x")
    labels=list(records)
    low=min(300,min(v["minimum"] for v in records.values()))
    high=max(300,max(v["maximum"] for v in records.values()))
    ax.set_xlim(low-(high-low)*.055,high+(high-low)*.07)
    ax.set_ylim(len(labels)-.48,-.52)
    ax.set_yticks(range(len(labels)),["again2" if x=="R" else x for x in labels],fontsize=10,weight="bold")
    ax.axvline(300,color="#c35720",ls="--",lw=1.3,alpha=.85)
    ax.set_xlabel("Decode tokens/s",color=DIM,labelpad=7)
    ax.set_title(title,loc="left",color=NAVY,fontsize=12,pad=16,weight="bold")
    trans=ax.get_yaxis_transform()
    ax.text(1.04,1.07,"≥300",transform=ax.transAxes,ha="center",color="#a44a20",fontsize=10,weight="bold")
    for i,row in enumerate(records.values()):
        color="#51718a" if i==0 else "#007967"
        v=np.array(row["task_rate"])
        # Stack nearby observations in deterministic rows to keep equal values visible.
        step=(ax.get_xlim()[1]-ax.get_xlim()[0])*.016
        placed=[]
        for x in sorted(v):
            free=next(k for n in range(len(v)+1) for k in (n,-n)
                      if all(k!=j or x-left>step for left,j in placed))
            placed.append((x,free))
        x,y=np.array(placed).T
        ax.scatter(x,i+y*(.32/max(3.,np.abs(y).max())),s=12,alpha=.67,color=color,edgecolors="none")
        ax.scatter(row["median"],i,s=47,color=NAVY,marker="D",edgecolors="white",linewidth=.95,zorder=3)
        ax.text(1.04,i,f'{row["at_least_300"]}/40',transform=trans,va="center",ha="center",color=NAVY,fontsize=10)


def plot(groups,name,title,subtitle,foot):
    two=len(groups)==2
    fig=plt.figure(figsize=(12 if two else 9,5.55))
    fig.text(.043,.914,title,color=NAVY,size=18,weight="bold")
    fig.text(.043,.848,subtitle,color=DIM,size=10.5)
    for i,(panel,rows) in enumerate(groups):
        spread(fig,[.090+i*.48,.225,.35 if two else .775,.477],rows,panel)
    fig.text(.043,.055,foot,color=DIM,size=9)
    fig.savefig(HERE/name,dpi=145)
    plt.close(fig)


if __name__=="__main__":
    both=(HERE/"distribution-multi.json").exists()
    left="complete" if both else "dev"
    groups=[("Original tool tasks",data(HERE/f"distribution-{left}.json"))]
    if both:
        groups.append(("Tools with multiple arguments",data(HERE/"distribution-multi.json")))
    plot(groups,"spread.png","Decode rates across tool conversations",
         "One dot per conversation. Diamonds mark medians. Counts show tasks at or above 300.",
         "Development only. One CUDA 061 trace per drafter. Each task has equal weight. Prompt processing is excluded.")
    if (HERE/"distribution-report.json").exists():
        result=data(HERE/"distribution-report.json")
        plot([("CUDA 064",result["review-cuda064-agent"]),("ASM D029",result["review-asm-agent"])],
             "engineering-spread.png","Independent engineering conversations",
             "Each dot is the median rate for one task across five runs. Diamonds mark medians across tasks.",
             "40 simulated conversations  ·  Same greedy output IDs  ·  Counts show tasks reaching 300 decode tokens/s.")
