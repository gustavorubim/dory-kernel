"""seven_plot.py : the study of seven-word blocks as a picture for a phone, phone/5_seven.png"""
import re, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pipeline as P, climb as C, long_blocks as L
INK,SOFT,LINE="#1f2430","#6b7280","#e5e7eb"; plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"axes.edgecolor":LINE,"text.color":INK,"xtick.color":INK,"ytick.color":SOFT})
def bare(a,title,under):
    for s in ("top","right","left"): a.spines[s].set_visible(False)
    a.tick_params(length=0); a.set_title(title+"\n",loc="left",fontsize=19,fontweight="bold"); a.text(0,1.03,under,transform=a.transAxes,color=SOFT,fontsize=13)
def right(name,first=False):
    """From the log: before the first step, and with the finished weights, both on the texts that decide when to stop"""
    lines=open(C.A/f"runs/{name}.log",encoding="utf-8").read().split("\n"); l=next(l for l in lines if l.startswith("mine: right" if first else "texts that decided"))
    v=np.array([[float(x) for x in m.split()] for m in re.findall(r"right ((?:[\d.]+ ){6}[\d.]+)",l)]); assert v.shape==(3,7); return v.mean(0)
f,(a,b)=plt.subplots(2,1,figsize=(9,11.5),height_ratios=[1.7,1]); x=range(1,8)
sets=[("seven_ours",True,"Ours, trained on 3","#8fbcf0","--"),("seven_ours",False,"Ours, trained on 7","#257de0","-"),("seven_dspark",False,"DSpark 4 layers, trained on 7","#8a63d2","-")]
for n,first,label,color,style in sets:
    if first or P.final(n): y=right(n,first); a.plot(x,y,style,color=color,lw=3,marker="o",ms=8,label=label); a.text(7.12,y[-1],f"{y[-1]:.0f}%",va="center",fontsize=14)
a.set_ylim(50,90); a.set_xlim(.7,7.6); a.grid(axis="y",color=LINE); a.yaxis.set_major_formatter(lambda v,_:f"{v:.0f}%"); a.legend(loc="upper left",frameon=False,fontsize=13); bare(a,"How often each of seven guesses is right","On unseen texts, if all guesses before it were right.")
rows=[("Ours, up to 3 words","longer",3,.0308,0,"#8fbcf0"),("Ours, up to 7 words","seven_ours",7,.0308,.0097,"#257de0")]
if P.final("seven_dspark"): rows+=[("DSpark, up to 3 words","seven_dspark",3,.0305,0,"#c3b0ea"),("DSpark, up to 7 words","seven_dspark",7,.0305,0,"#8a63d2")]
v=[L.run(n,"odds",1.51,t,e,only=m)[0] for _,n,m,t,e,_ in rows]
b.tick_params(axis='y',colors=INK)
for i,(r,y) in enumerate(zip(rows,v)): b.barh(i,y,color=r[5],height=.5); b.text(y+.02,i,f"{y:.2f}"+(f"  ({100*(y/v[0]-1):+.1f}%)" if i else ""),va="center",fontsize=15)
b.set_yticks(range(len(rows)),[r[0] for r in rows],fontsize=14,color=INK); b.invert_yaxis(); b.set_xlim(0,2.6); b.set_xticks([]); b.spines["bottom"].set_visible(False)
bare(b,"Words in the time of one plain pass","Higher is better. Counts 1.51 plain passes for a pass over 5 to 8 words.")
f.subplots_adjust(left=.25,right=.96,top=.93,bottom=.03,hspace=.3); q=a.get_position(); a.set_position([.08,q.y0,.88,q.height]); f.savefig(C.A/"phone/5_seven.png",dpi=120)
