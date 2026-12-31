"""plot_size.py OUT.png : does a drafter with 2 to 5 times as many numbers guess better, and is it worth its time? For a phone."""
import json, sys, pathlib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, climb as C
H=pathlib.Path(__file__).parent; INK,SOFT,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK,"axes.edgecolor":GRID,"xtick.color":SOFT,"ytick.color":SOFT})
ALL=[("size_1x","31 M (today)","#257de0",{"options":{"layers":2}}),("size_2x","72 M, 2x","#f47230",{"dim":1024,"options":{"layers":2}}),("size_3x","97 M, 3x","#00b894",{"dim":1024,"options":{"layers":4}}),("size_5x","154 M, 5x","#6a4ce2",{"dim":1536,"options":{"layers":3}})]
def steps(n):
    out=[]; p=H/f"runs/{n}.jsonl"
    for l in open(p,encoding="utf-8") if p.exists() else []:
        try: d=json.loads(l)
        except ValueError: continue
        if d["what"]=="step": out.append((d["step"],sum(t["few"] for t in d["tests"])/3,sum(sum(t["loss"]) for t in d["tests"])/9))
    return out
runs=[(n,l,c,k,steps(n)) for n,l,c,k in ALL]; runs=[r for r in runs if len(r[4])>=3]
def cost(k): m,_,t=C.size(k,18072); return (1.15+t)/C.share(m)
base=runs[0][4][-1][1]; b=cost(ALL[0][3])
f,(a,w,d)=plt.subplots(3,1,figsize=(9,16),gridspec_kw={"height_ratios":[1.1,1.1,.22*len(runs)+.15],"hspace":.42})
for x,k,t in ((a,2,"Loss on texts it never saw (lower is better)"),(w,1,"Words per pass on texts it never saw (higher is better)")):
    for n,l,c,q,s in runs: x.plot([p[0] for p in s],[p[k] for p in s],color=c,lw=2,label=l)
    x.set_title(t,loc="left",fontsize=15); x.grid(axis="y",color=GRID,lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_xlabel("Training steps",color=SOFT); x.set_xlim(450,4050)
    [q.set_visible(False) for q in x.spines.values()]; v=[p[k] for r in runs for p in r[4] if p[0]>=500]; m=.05*(max(v)-min(v)); x.set_ylim(min(v)-m,max(v)+m)
a.legend(frameon=False,fontsize=13,ncols=2,loc="upper right"); table=[]
for i,(n,l,c,q,s) in enumerate(runs[1:]):
    got=100*(s[-1][1]/base-1); need=100*(cost(q)/b-1); table.append((l,round(s[-1][1],4),round(s[-1][2],4),round(got,2),round(need,2)))
    d.barh(i-.18,got,height=.32,color=c); d.barh(i+.18,need,height=.32,color="#d5d5d5"); d.text(max(got,0)+.2,i-.18,f"{got:+.1f}% words",va="center",fontsize=13); d.text(need+.2,i+.18,f"needs {need:+.1f}% to pay for itself",va="center",fontsize=13,color=SOFT)
d.axvline(0,color=SOFT,lw=1); d.set_yticks(range(len(runs)-1),[r[1] for r in runs[1:]]); d.invert_yaxis(); d.set_xticks([]); d.set_xlim(min([0]+[t[3] for t in table])*1.1,max([1]+[t[4] for t in table])*1.95); d.tick_params(length=0,labelcolor=INK)
[q.set_visible(False) for q in d.spines.values()]; d.set_title("What it gains, and what it must gain",loc="left",fontsize=15)
f.text(.03,.975,"Does a bigger drafter pay for itself?",fontsize=21,fontweight="bold"); f.text(.03,.955,"4,000 steps each from nothing, same texts and seed, three guesses. Numbers in the network in millions.",color=SOFT,fontsize=13)
f.subplots_adjust(left=.2,right=.96,top=.915,bottom=.03)
for x in (a,w): p=x.get_position(); x.set_position([.08,p.y0,.88,p.height])
f.savefig(sys.argv[1],dpi=110); print(steps(ALL[0][0])[-1:],table)
