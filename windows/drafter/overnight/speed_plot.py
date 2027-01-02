"""Original four speed prompts, five pairs, same Windows 064 executable."""
from chart import HERE, NAVY, DIM, LINE, style, data, plt, np


def paired():
    source=data(HERE/"speed-064agent.json")
    assert source["stable_control"] and source["name"]=="I4" and source["exact_outputs"]==384
    arms=("R","I4")
    colors=("#486985","#007b67")
    values=np.array([[q["decode"] for q in source["observations"] if q["weights"]==k] for k in arms])
    assert values.shape==(2,5) and np.allclose(np.median(values,axis=1),
           [source[k]["median"] for k in ("control","trial")])
    x=np.arange(1,6)
    fig=plt.figure(figsize=(10.2,5.05))
    fig.text(.045,.894,"Windows 064 on the original four prompts",fontsize=18,color=NAVY,weight="bold")
    fig.text(.045,.814,"One pair per column. Each run checks 384 outputs and times 380 decoded tokens.",
             color=DIM,fontsize=10.6)
    ax=fig.add_axes([.090,.234,.603,.476])
    style(ax)
    ax.set_xlim(.54,5.46)
    ax.set_ylim(312,320.7)
    ax.set_yticks([312,314,316,318,320])
    ax.set_xticks(x,[f"Pair {i}" for i in x])
    ax.set_ylabel("Decode tokens/s",fontsize=10,labelpad=8,color=DIM)
    ax.vlines(x,*values,colors="#c0d0d8",lw=2,zorder=1)
    ax.axhline(318,ls="--",lw=1.1,color="#bf642b")
    for i,series in enumerate(values):
        ax.scatter(x,series,color=colors[i],s=58,edgecolors="white",linewidth=.85,zorder=4)
        for k,v in zip(x,series):
            ax.text(k,v+(.54 if i else -.55),f"{v:.2f}",ha="center",va="center",
                    color=colors[i],fontsize=9.5,weight="bold")
    for i,(name,y) in enumerate([("again2 median",.416),("I4 median",.658)]):
        fig.text(.75,y,name,color=colors[i],fontsize=11.2,weight="bold")
        fig.text(.748,y-.092,f"{np.median(values[i]):.2f}",color=colors[i],fontsize=24,weight="bold")
    fig.text(.75,.208,f'{source["median_paired"]:+.2%} paired median',color=NAVY,fontsize=10.4,weight="bold")
    fig.text(.045,.103,"The dashed line marks 318 tokens/s. I4 won all five pairs and exceeded 318 in four.",
             color=DIM,fontsize=9.6)
    fig.text(.045,.045,"RTX 4070  ·  Same executable, alternating order, identical greedy output IDs  ·  Optional research comparison",
             color=DIM,fontsize=9.1)
    fig.savefig(HERE/"speed-064.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    paired()
