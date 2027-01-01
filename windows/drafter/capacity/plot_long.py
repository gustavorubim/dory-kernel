"""plot_long.py OUT.png : the long trainings with seven guesses, and what each drafter is worth in the engine. For a phone."""
import json, sys, pathlib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, verdict as V
H=pathlib.Path(__file__).parent; INK,SOFT,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK,"axes.edgecolor":GRID,"xtick.color":SOFT,"ytick.color":SOFT})
ALL=[("more_text","Today's shape, 36% more text","#f47230"),("deep4","4 layers, 36% more text","#6a4ce2"),("again","Once more, with 9% more text","#00b894"),("again2","And again, with 8% more text","#d6336c")]
BARS=[("deployed_1","The old drafter","#257de0"),("third_epoch_2","Best single one so far","#9aa7b4"),("soup_top","Average of 6","#9aa7b4"),*ALL,*[(a.split("=")[0],a.split("=")[1],"#ee7fac") for a in sys.argv[2:]]]
def rows(n):
    p=H/f"runs/{n}.jsonl"; return [d for d in map(json.loads,open(p,encoding="utf-8")) if d["what"]=="step"] if p.exists() else []
mean=lambda d,k: sum((sum(t[k])/len(t[k]) if isinstance(t[k],list) else t[k]) for t in d["tests"])/len(d["tests"])
last=lambda n: json.loads(open(H/f"runs/{n}.jsonl",encoding="utf-8").readlines()[-1])
runs=[(n,l,c,rows(n)) for n,l,c in ALL]; runs=[r for r in runs if len(r[3])>=2]; bars=[]
for n,l,c in BARS:
    p=V.T/n if (V.T/f"{n}.policy").exists() else V.H/n; f=V.H/f"{n}.finished"
    if p.with_suffix(".policy").exists() and (f.exists() or V.T in p.parents): bars.append((l,c,1000*V.S.C.mean(V.one(p,json.load(open(f))["options"]["layers"] if f.exists() else 2))))
f,(a,b,d)=plt.subplots(3,1,figsize=(9,16),gridspec_kw={"hspace":.42,"height_ratios":[1.1,1.1,.21*len(bars)+.1]})
for x,k,t in ((a,"loss","Loss on texts it never saw, 7 guesses (lower is better)"),(b,"few","Words per pass, up to 3 guesses (higher is better)")):
    for n,l,c,s in runs: x.plot([q["step"] for q in s],[mean(q,k) for q in s],color=c,lw=2.2,label=l)
    for n,w,c in (("soup_same","the old drafter","#257de0"),("soup_top","average of six, their start",SOFT)): y=mean(last(n),k); x.axhline(y,color=c,lw=1.6,ls="--"); x.text(9950,y,w,ha="right",va="bottom",fontsize=12.5)
    x.set_title(t,loc="left",fontsize=15); x.grid(axis="y",color=GRID,lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_xlabel("Training steps",color=SOFT); [q.set_visible(False) for q in x.spines.values()]
a.legend(frameon=False,fontsize=13,loc="upper right")
for i,(l,c,v) in enumerate(bars): g=100*(v/bars[0][2]-1); d.barh(i,g,color=c,height=.6); d.text(g+.06,i,f"{v:.1f}"+("" if i==0 else f"  ({g:+.1f}%)"),va="center",fontsize=14)
d.set_yticks(range(len(bars)),[q[0] for q in bars]); d.invert_yaxis(); d.set_xticks([]); d.set_xlim(0,1.35*max(100*(q[2]/bars[0][2]-1) for q in bars)); d.tick_params(length=0,labelcolor=INK); [q.set_visible(False) for q in d.spines.values()]
d.axvline(0,color=SOFT,lw=1); d.set_title("Estimated tokens per second, C++ engine with 055's times, the same 458 texts",loc="left",fontsize=14,x=-.42)
f.text(.03,.975,"Training the drafter on more text",fontsize=21,fontweight="bold"); f.text(.03,.955,"Each run starts from the one before: orange, green, red. They dip first, as the learning rate starts high.",color=SOFT,fontsize=13)
f.subplots_adjust(left=.32,right=.96,top=.915,bottom=.03)
for x in (a,b): p=x.get_position(); x.set_position([.09,p.y0,.87,p.height])
f.savefig(sys.argv[1],dpi=110); print([(q[0],round(q[2],1),round(100*(q[2]/bars[0][2]-1),2)) for q in bars])
