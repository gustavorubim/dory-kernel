"""What survives from one prompt to the next? Development-only cache accounting."""
import json
import sys
from build import HERE, ROOT

STUDY = ROOT / "worktrees/win-drafter-agentic/windows/drafter/agentic"
OUT = HERE / "turns.json"


def common(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x != y),min(len(a),len(b)))


def collect():
    sys.path.insert(0,str(STUDY))
    from compare import reuse
    from report import arm
    from validation import check
    cold, before = arm("dev-R-cold1")
    warm, after = arm("dev-R-warm1")
    assert cold["source"] == warm["source"] == "dev-R" and cold["weights"] == warm["weights"] == "R"
    tasks, cfg = check("dev-R")
    assert cfg["split"] == "dev"
    rows = {name:dict(requests=0, tokens=0, reused=0, matching_prompt=0, matching_with_output=0,
                      cold_ttft=0., warm_ttft=0.) for name in ("first","tool","question")}
    for task,c,h in zip(tasks,before,after,strict=True):
        assert task["id"] == c["id"] == h["id"]
        previous, output = [], []
        for i,(r,a,b) in enumerate(zip(task["requests"],c["requests"],h["requests"],strict=True)):
            prompt = r["prompt"]
            assert a["prompt"] == b["prompt"] == len(prompt)
            assert a["reused"] == 0 and b["reused"] == reuse(previous,prompt)
            x,y = common(previous,prompt), common(previous+output,prompt)
            assert b["reused"] <= x <= y <= len(prompt)
            stage = "first" if not i else "tool" if r["step"] else "question"
            v=rows[stage]
            v["requests"] += 1
            v["tokens"] += len(prompt)
            v["reused"] += b["reused"]
            v["matching_prompt"] += x
            v["matching_with_output"] += y
            v["cold_ttft"] += a["ttft"]
            v["warm_ttft"] += b["ttft"]
            previous, output = prompt, r["out"]
    assert sum(v["requests"] for v in rows.values()) == cold["requests"] == warm["requests"]
    assert sum(v["tokens"] for v in rows.values()) == cold["prompt"] == warm["prompt"]
    assert sum(v["reused"] for v in rows.values()) == warm["reused"]
    for v in rows.values():
        for key in ("cold_ttft","warm_ttft"):
            v[key+"_ms"] = 1000*v.pop(key)/v["requests"]
    return rows


def plot(data):
    import matplotlib.pyplot as plt
    from report import NAVY, DIM, BLUE, GREEN
    plt.rcParams.update({"font.size":10,"text.color":NAVY,"axes.labelcolor":DIM,"xtick.color":DIM,
        "ytick.color":DIM,"axes.edgecolor":"#dce4eb","axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.axisbelow":True})
    fig, (ax,bx) = plt.subplots(1,2,figsize=(11.6,4.85),dpi=115)
    fig.subplots_adjust(left=.133,right=.965,top=.727,bottom=.283,wspace=.32)
    fig.text(.036,.89,"Dory V2   /   Where prefix reuse helps",weight="bold",fontsize=17)
    fig.text(.037,.805,"CUDA 061   •   R drafter   •   40 development conversations   •   One live pair with identical outputs",color=DIM,fontsize=10.6)
    ax.set_title("Mean time to first token, ms",loc="left",pad=12,weight="bold",fontsize=11)
    bx.set_title("Share of input tokens",loc="left",pad=12,weight="bold",fontsize=11)
    labels = ["First request","Tool result","New question"]
    for i,(label,v) in enumerate(zip(labels,data.values(),strict=True)):
        y=2-i
        for j,(key,name,color) in enumerate([("cold_ttft_ms","Cold",BLUE),("warm_ttft_ms","Cached",GREEN)]):
            val=v[key]
            at=y + (.5-j)*.35
            ax.barh(at,val,height=.305,color=color,label=name if not i else None)
            ax.text(val+6,at,f"{val:.0f}",va="center",weight="bold",size=9.5)
        left=0
        for key,name,color in [("reused","Reused",GREEN),("matching_prompt","Matched but reread","#a5cca8"),("tokens","Different","#dae2ea")]:
            right=v[key]/v["tokens"]
            bx.barh(y,right-left,left=left,height=.54,color=color,label=name if not i else None)
            if right-left>.10:
                bx.text((right+left)/2,y,f"{right-left:.0%}",ha="center",va="center",weight="bold",color="white" if not left and right<1 else NAVY,fontsize=9.3)
            left=right
    ax.set_yticks([2,1,0],labels)
    ax.set_xlim(0,max(v["cold_ttft_ms"] for v in data.values())*1.17)
    ax.grid(axis="x",color="#e4eaf0")
    bx.set_yticks([2,1,0],[f'{v["requests"]} calls' for v in data.values()])
    bx.set_xlim(0,1)
    bx.set_xticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"])
    for p,n in ((ax,2),(bx,3)):
        p.legend(loc="lower center",bbox_to_anchor=(.5,-.375),ncol=n,frameon=False,fontsize=9,columnspacing=1.1,handlelength=1.25)
        p.set_ylim(-.51,2.51)
        p.tick_params(length=0,pad=6)
    fig.text(.037,.04,"The cache saves complete prompt blocks. New user questions change earlier history when the renderer drops prior reasoning.",color=DIM,fontsize=9.3)
    fig.savefig(HERE / "turns.png")


if __name__ == "__main__":
    if "--collect" in sys.argv:
        OUT.write_text(json.dumps(collect(),indent=2)+"\n")
    else:
        plot(json.loads(OUT.read_text()))
