"""plot_long.py OUT.png : the long trainings with seven guesses against today's drafter. For a phone."""
import json, sys, pathlib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H=pathlib.Path(__file__).parent; R=H.parents[2]; INK,SOFT,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK,"axes.edgecolor":GRID,"xtick.color":SOFT,"ytick.color":SOFT})
ALL=[("more_data","Today's shape, 42% more text","#f47230"),("deep4_gqa","4 layers with GQA, 42% more text","#6a4ce2")]+[(a.split("=")[0],a.split("=")[1],c) for a,c in zip(sys.argv[2:],("#00b894","#ee7fac","#8a5a2b"))]
def rows(p):
    out=[]
    for l in open(p,encoding="utf-8") if p.exists() else []:
        try: d=json.loads(l)
        except ValueError: continue
        if d["what"]=="step" and "tests" in d: out.append(d)
    return out
runs=[(n,l,c,rows(H/f"runs/{n}.jsonl")) for n,l,c in ALL]; runs=[r for r in runs if len(r[3])>=2]
f,ax=plt.subplots(3,1,figsize=(9,16),gridspec_kw={"hspace":.4}); names=["Texts by Dory on old questions","Invented questions","Real people's questions"]
mean=lambda d,k: sum((sum(t[k])/len(t[k]) if isinstance(t[k],list) else t[k]) for t in d["tests"])/len(d["tests"])
for x,g,t in ((ax[0],lambda d: mean(d,"loss"),"Loss on texts it never saw (lower is better)"),(ax[1],lambda d: mean(d,"few"),"Words per pass, up to 3 guesses (higher is better)"),(ax[2],lambda d: d["tests"][-1]["few"],"The same, only questions by real people")):
    for n,l,c,s in runs: x.plot([d["step"] for d in s],[g(d) for d in s],color=c,lw=2.2,label=l)
    x.set_title(t,loc="left",fontsize=15); x.grid(axis="y",color=GRID,lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_xlabel("Training steps",color=SOFT); [q.set_visible(False) for q in x.spines.values()]
    v=[g(d) for r in runs for d in r[3]]; m=.06*(max(v)-min(v)); x.set_ylim(min(v)-m,max(v)+m)
ax[0].legend(frameon=False,fontsize=13,loc="upper right"); f.text(.03,.975,"Longer training on more text",fontsize=21,fontweight="bold"); f.text(.03,.955,"Both start from the finished three-guess drafter and learn seven guesses.",color=SOFT,fontsize=13)
f.subplots_adjust(left=.09,right=.96,top=.915,bottom=.045); f.savefig(sys.argv[1],dpi=110); print([(r[0],r[3][-1]["step"],round(mean(r[3][-1],"few"),4)) for r in runs])
