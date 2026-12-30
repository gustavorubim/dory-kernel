"""phone.py OUT_FOLDER NAME=LABEL,... [NAME=LABEL,...] (with the second list only the designs against each other, and after it a file name and a title) : the climb as pictures that are easy to read on a phone: loss curves, words per pass, the climb, and speed against llama.cpp"""
import sys, json, pathlib, pipeline as P, climb as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT=pathlib.Path(sys.argv[1]); OUT.mkdir(exist_ok=True); runs=[x.split("=") for x in sys.argv[2].split(",")]
COLORS=["#257de0","#f47230","#00b894","#f2a600","#8a63d2","#6b7280"]; DASH=["-",(0,(6,2)),(0,(1.5,1.5)),(0,(6,2,1.5,2)),(0,(3,1.5)),(0,(8,3,2,3))]; INK="#1f2430"; SOFT="#6b7280"
plt.rcParams.update({"font.family":"Segoe UI","font.size":15,"text.color":INK,"axes.edgecolor":"#c9ccd3","axes.labelcolor":SOFT,"xtick.color":SOFT,"ytick.color":SOFT,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.grid":True,"axes.grid.axis":"y","grid.color":"#e8eaee","ytick.left":False,"axes.axisbelow":True})
SHARE=(1,.8,.64); loss=lambda v:sum(a*b for a,b in zip(v,SHARE))/sum(SHARE[:len(v)]); mean=lambda v:sum(v)/len(v)
OWN={"longer":"#257de0","all_data":"#2e9e3f","all_data_2":"#97cf9f","diffusion":"#f47230","dflash":"#00b894","dspark":"#f2a600","dspark_deep":"#8a63d2","dspark_loss":"#6b7280","diffusion_deep":"#e24d8b","longer_2":"#8fbcf0","three_layers":"#d9480f","three_layers_2":"#f0a98a","wide_768":"#00897b","wide_768_2":"#7fc9c0","big_hidden":"#6d4fc2","big_hidden_2":"#b7a7e6"}      # each design keeps its colour in every picture of the study
def curve(name,what):
    L=P.lines(name)
    if what=="learn": v=[(l["step"],loss(l["learning"])) for l in L if l["what"]=="learn"]; k=max(1,min(8,len(v)//10)); return [(v[i+k-1][0],mean([y for _,y in v[i:i+k]])) for i in range(0,len(v)-k+1,k)]
    return [(l["step"],mean([loss(t["loss"][:3]) for t in l["tests"]]) if what=="loss" else mean([t["few"] for t in l["tests"]])) for l in L if l["what"]=="step"]
def draw(ax,what,title,under,lo=None,hi=None,own={}):
    ends=[]
    for k,(n,label) in enumerate(runs):
        c=own.get(n,COLORS[k%len(COLORS)])
        v=curve(n,what)
        if not v: continue
        ax.plot(*zip(*v),color=c,ls=DASH[k],lw=2.6); ax.plot(*v[-1],"o",color=c,ms=8,mec="white",mew=1.5); ends.append([v[-1][1],v[-1][0],label+("" if P.final(n) else " (running)"),c,v[-1][1]])
    ax.set_ylim(lo,hi); a,b=ax.get_ylim(); gap=(b-a)*.062; ends.sort()
    for i in range(1,len(ends)): ends[i][0]=max(ends[i][0],ends[i-1][0]+gap)
    right=max(e[1] for e in ends)
    for y,x,label,c,v in ends: ax.annotate(f"{label}  {v:.2f}",(x,v),(right*1.03,y),color=INK,fontsize=13,va="center",annotation_clip=False,arrowprops=dict(arrowstyle="-",color=c,lw=1,shrinkB=6,shrinkA=2,relpos=(0,.5)))
    ax.set_title(title+"\n",loc="left",fontsize=19,fontweight="bold"); ax.text(0,1.025,under,transform=ax.transAxes,color=SOFT,fontsize=13); ax.set_xlabel("training steps"); ax.xaxis.set_major_formatter(lambda v,_:f"{v:,.0f}"); ax.set_xlim(0,right*1.01)
def study(names,out,title,losses=(1.4,4.2),words=(1.4,2.4)):
    """Designs against each other at the same number of steps: loss, words per pass, and which guess is right how often"""
    global runs
    keep,runs=runs,names; f,ax=plt.subplots(3,1,figsize=(9,17)); draw(ax[0],"loss",title+": loss on unseen texts","Lower is better."+(" For DFlash and diffusion: with all words still unknown." if any(n in ("dflash","diffusion","diffusion_deep") for n,_ in names) else ""),*losses,OWN); draw(ax[1],"few",title+": words per pass","Higher is better.",*words,OWN)
    last=min(max(l["step"] for l in P.lines(n) if l["what"]=="step") for n,_ in names); a=ax[2]; top=0
    for k,(n,label) in enumerate(names):
        l=[l for l in P.lines(n) if l["what"]=="step" and l["step"]<=last][-1]; v=[100*mean([t["right"][i] if t["right"][i]<=1 else t["right"][i]/100 for t in l["tests"]]) for i in range(3)]; w=.8/len(names)
        for i,y in enumerate(v): a.bar(i-.4+w*(k+.5),y,width=w*.92,color=OWN.get(n,COLORS[k%len(COLORS)]),label=label if i==0 else None); a.text(i-.4+w*(k+.5),y+1,f"{y:.0f}",ha="center",fontsize=13 if len(names)<5 else 11,color=INK); top=max(top,y)
    a.set_xticks([0,1,2],["first guess","second guess","third guess"],color=INK); a.set_ylim(0,top*(1.3 if len(names)<5 else 1.45)); a.yaxis.set_major_formatter(lambda v,_:f"{v:.0f}%"); a.legend(loc="upper left",ncols=2,frameon=False,fontsize=13)
    a.set_title(f"How often a guess is right, at step {last:,}\n",loc="left",fontsize=19,fontweight="bold"); a.text(0,1.025,"On unseen texts, if all guesses before it were right.",transform=a.transAxes,color=SOFT,fontsize=13)
    f.subplots_adjust(left=.08,right=.68,top=.95,bottom=.03,hspace=.36); q=a.get_position(); a.set_position([.08,q.y0,.88,q.height]); f.savefig(OUT/out,dpi=120); plt.close(f); runs=keep
if len(sys.argv)>3: study([x.split("=") for x in sys.argv[3].split(",")],*((sys.argv[4],sys.argv[5],(1.4,3.1),(1.65,2.4)) if len(sys.argv)>5 else ("4_diffusion.png","The study"))); sys.exit()
f,ax=plt.subplots(2,1,figsize=(9,12.5)); draw(ax[0],"loss","Loss on texts it has never seen","Lower is better. This one counts.",1.4,3.7); draw(ax[1],"learn","Loss on the texts it learns from","Lower is better, but a low value here can also mean memorising.",1,4.5)
f.subplots_adjust(left=.07,right=.68,top=.93,bottom=.06,hspace=.36); f.savefig(OUT/"1_loss.png",dpi=130); plt.close(f)
f,ax=plt.subplots(figsize=(9,6.6)); draw(ax,"few","Words per pass while training","Higher is better: more right guesses, faster engine.",1.4,2.45); f.subplots_adjust(left=.08,right=.68,top=.85,bottom=.12); f.savefig(OUT/"2_words.png",dpi=130); plt.close(f)
# the climb, and the engine
fresh=json.load(open(C.A/"again.json")); rows=[r for r in C.ledger() if "gain" in r]; best=json.load(open(C.A/"runs/base.result.json"))["score"]; start=best; xs,ys=[0],[1.]
f,(a,b)=plt.subplots(2,1,figsize=(9,11.5),gridspec_kw={"height_ratios":[1.5,1]})
for i,r in enumerate(rows,1):
    v=best*(1+fresh.get(r["name"],r)["gain"]); xs+=[i]; ys+=[best/start]
    if r["verdict"]=="merge": best=v; xs+=[i]; ys+=[best/start]; a.plot(i,100*(v/start-1),"o",color=COLORS[0],ms=12,mec="white",mew=1.5,zorder=3); a.annotate(f"{r['name'].replace('_',' ')}  {100*fresh.get(r['name'],r)['gain']-.001:+.1f}%",(i,100*(v/start-1)),(-8,16),textcoords="offset points",ha="right" if i>3 else "left",fontsize=14,fontweight="bold")
    else: a.plot(i,100*(v/start-1),"o",color="#b3b7c0",ms=9,mec="white",mew=1.5,zorder=2)
a.plot(xs,[100*(y-1) for y in ys],color=COLORS[0],lw=2.8,zorder=1); a.set_title("The climb so far\n",loc="left",fontsize=19,fontweight="bold"); a.text(0,1.02,"Gain over the starting point. Blue: merged. Grey: not good enough.",transform=a.transAxes,color=SOFT,fontsize=13); a.set_xlabel("tries"); a.yaxis.set_major_formatter(lambda v,_:f"{v:+.0f}%"); a.margins(y=.12); a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2)); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
e,c=(json.load(open(C.A/f"runs/{n}.result.json"))["kept"] for n in ("engine",json.load(open(C.CHAMPION))["run"])); bars=[("llama.cpp",64.15,"#b3b7c0","64"),("Our engine now",241.5,COLORS[0],"242"),("With the champion",241.5*c/e,None,f"about {241.5*c/e:.0f} (estimate)")]
real=json.load(open(C.A/"engine_test.json")).get("judge",{})
if real.get("run")==json.load(open(C.CHAMPION))["run"]: bars[2]=("With the champion",real["after"],COLORS[0],f"{real['after']:.0f} (test copy)")
for i,(n,v,col,t) in enumerate(bars): b.barh(-i,v,height=.62,color=col or "white",edgecolor=col or COLORS[0],ls="-" if col else "--",lw=2); b.text(v+4,-i,t,va="center",fontsize=15,fontweight="bold")
b.set_yticks([0,-1,-2],[x[0] for x in bars],fontsize=15,color=INK); b.grid(False); b.set_xticks([]); b.spines["bottom"].set_visible(False); b.set_xlim(0,400); b.set_title("Tokens per second",loc="left",fontsize=19,fontweight="bold")
f.subplots_adjust(left=.22,right=.96,top=.93,bottom=.03,hspace=.3); p=a.get_position(); a.set_position([.1,p.y0,.86,p.height]); f.savefig(OUT/"3_climb.png",dpi=130)
