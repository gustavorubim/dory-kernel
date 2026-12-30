"""seven_curves.py : the training curves of the seven-word blocks as a picture for a phone, phone/6_seven_curves.png"""
import re, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pipeline as P, climb as C
INK,SOFT,LINE="#1f2430","#6b7280","#e5e7eb"; plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"axes.edgecolor":LINE,"text.color":INK,"xtick.color":SOFT,"ytick.color":SOFT})
RUNS=[("seven_ours","Ours","#257de0","-"),("seven_all","Final: all data","#2e9e3f",(0,(5,1.5))),("seven_dspark","DSpark 4 layers","#8a63d2",(0,(3,1.5)))]; SHARE=.8**np.arange(7)
def steps(n): return [l for l in P.lines(n) if l["what"]=="step"]
def start(n):
    l=next(l for l in open(C.A/f"runs/{n}.log",encoding="utf-8") if l.startswith("mine: right")); return np.mean([float(x) for x in re.findall(r"\(([\d.]+) with 7\)",l)])
f,ax=plt.subplots(3,1,figsize=(9,17))
def look(a,title,under,x="training steps on seven words"):
    for s in ("top","right","left"): a.spines[s].set_visible(False)
    a.tick_params(length=0); a.grid(axis="y",color=LINE); a.set_axisbelow(True); a.set_title(title+"\n",loc="left",fontsize=19,fontweight="bold"); a.text(0,1.03,under,transform=a.transAxes,color=SOFT,fontsize=13); a.set_xlabel(x,color=SOFT)
for k,(n,label,color,style) in enumerate(RUNS):
    s=steps(n); running="" if P.final(n) else " (running)"
    for a,v in ((ax[0],[(l["step"],np.mean([(np.array(t["loss"])*SHARE).sum()/SHARE.sum() for t in l["tests"]])) for l in s]),(ax[1],[(0,start(n))]+[(l["step"],np.mean([t["most"] for t in l["tests"]])) for l in s])):
        a.plot(*zip(*v),color=color,ls=style,lw=2.8); a.plot(*v[-1],"o",color=color,ms=9,mec="white",mew=1.5); a.annotate(f"{label}{running}  {v[-1][1]:.2f}",v[-1],((-8,-13 if a is ax[0] else 15) if running else (12,0)),textcoords="offset points",ha="right" if running else "left",va="center",fontsize=13,annotation_clip=False)
    y=np.mean([t["loss"] for t in s[-1]["tests"]],axis=0); x=np.arange(1,8)+(k-1)*.28; ax[2].bar(x,y,width=.26,color=color,label=f"{label}, step {s[-1]['step']:,}")
    for a,b in zip(x,y): ax[2].text(a,b+.05,f"{b:.1f}",ha="center",fontsize=10)
for a in ax[:2]: a.set_xlim(0,4050); a.xaxis.set_major_formatter(lambda v,_:f"{v:,.0f}")
look(ax[0],"Seven words: loss on unseen texts","Lower is better. Earlier guesses count more."); look(ax[1],"Seven words: words per pass","Higher is better. Up to seven guesses, at step 0 with the three-word training only.")
look(ax[2],"Loss of each guess","Lower is better.","guess"); ax[2].set_xticks(range(1,8)); ax[2].set_ylim(0,4); ax[2].legend(loc="upper left",frameon=False,fontsize=13)
f.subplots_adjust(left=.08,right=.68,top=.95,bottom=.04,hspace=.38); q=ax[2].get_position(); ax[2].set_position([.08,q.y0,.88,q.height]); f.savefig(C.A/"phone/6_seven_curves.png",dpi=120)
