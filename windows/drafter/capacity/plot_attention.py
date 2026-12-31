"""plot_attention.py OUT.png : training curves and result of the attention variants, for a phone."""
import json, sys, pathlib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H=pathlib.Path(__file__).parent; INK,SOFT,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK,"axes.edgecolor":GRID,"xtick.color":SOFT,"ytick.color":SOFT})
ALL=[("regular","Regular attention","#257de0"),("gqa2","GQA, 2 keys for 8 heads","#f47230"),("mla_shared","MLA, small","#00b894"),("mla_16heads","MLA, 16 heads","#6a4ce2"),("mla_3layers","MLA, 3 layers","#ee7fac"),("gqa2_3layers","GQA, 3 layers","#8a5a2b"),("regular_3layers","Regular, 3 layers","#008a17")]
def steps(n):
    p=H/f"runs/{n}.jsonl"; out=[]
    if p.exists():
        for l in open(p,encoding="utf-8"):
            try: d=json.loads(l)
            except ValueError: continue
            if d["what"]=="step": out.append((d["step"],sum(t["few"] for t in d["tests"])/3,sum(sum(t["loss"]) for t in d["tests"])/9))
    return out
def result(n):
    for q in (H/f"runs/{n}.result.json",):
        if q.exists(): return json.load(open(q,encoding="utf-8"))
runs=[(n,l,c,steps(n),result(n)) for n,l,c in ALL]; runs=[r for r in runs if len(r[3])>=3]
f,(a,b,d)=plt.subplots(3,1,figsize=(9,16),gridspec_kw={"height_ratios":[1.15,1.15,.24*len(runs)+.1],"hspace":.42})
for x,k,t in ((a,2,"Loss on texts it never saw (lower is better)"),(b,1,"Words per pass on texts it never saw (higher is better)")):
    for n,l,c,s,r in runs: x.plot([p[0] for p in s],[p[k] for p in s],color=c,lw=2,label=l)
    x.set_title(t,loc="left",fontsize=15,color=INK); x.grid(axis="y",color=GRID,lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_xlabel("Training steps",color=SOFT); x.set_xlim(1000,6100)
    [q.set_visible(False) for q in x.spines.values()]
    v=[p[k] for r in runs for p in r[3] if p[0]>=1000]; m=.05*(max(v)-min(v)); x.set_ylim(min(v)-m,max(v)+m)
a.legend(frameon=False,fontsize=12.5,ncols=2,loc="upper right")
done=[r for r in runs if r[4]]; base=next(r[4]["score"] for r in done if r[0]=="regular")
for i,(n,l,c,s,r) in enumerate(done): v=100*(r["score"]/base-1); d.barh(i,v if n!="regular" else 0,color=c,height=.6); d.text(max(v,0)+.05,i,"today" if n=="regular" else f"{v:+.1f}%",va="center",fontsize=14,color=INK)
d.axvline(0,color=SOFT,lw=1); d.set_yticks(range(len(done)),[r[1] for r in done]); d.invert_yaxis(); d.set_xticks([]); lo=min(100*(r[4]["score"]/base-1) for r in done); hi=max(100*(r[4]["score"]/base-1) for r in done); d.set_xlim(min(lo*1.1,-.2),max(hi,0)+.6); d.tick_params(length=0,labelcolor=INK)
[q.set_visible(False) for q in d.spines.values()]; d.set_title("Score: words per pass, minus the time and memory of the drafter",loc="left",fontsize=15,color=INK)
f.text(.03,.975,"Which attention suits the drafter?",fontsize=21,fontweight="bold"); f.text(.03,.955,"Each run: 6,000 steps, same texts, same seed. Differences under 0.5% can be luck.",color=SOFT,fontsize=13)
f.subplots_adjust(left=.27,right=.96,top=.915,bottom=.03); 
for x in (a,b): p=x.get_position(); x.set_position([.08,p.y0,.88,p.height])
f.savefig(sys.argv[1],dpi=110); print([ (r[0],r[4] and round(r[4]["score"],4)) for r in runs])
