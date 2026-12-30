"""long_plot.py : the speed after longer texts as a picture for a phone"""
import json, pathlib, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
B=pathlib.Path(__file__).resolve().parent; d=json.load(open(B/"long_context.json")); INK,SOFT,LINE="#1f2430","#6b7280","#e5e7eb"; x=[int(k) for k in d["ours"]]
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"axes.edgecolor":LINE,"text.color":INK,"xtick.color":SOFT,"ytick.color":SOFT}); f,ax=plt.subplots(3,1,figsize=(9,16))
need=[d["ours"][str(x[0])][2]+(n-x[0])*36864/504e9*1e3 for n in x]
for a,i,title,under,hi in ((ax[0],0,"Writing speed","Words per second, higher is better. It also jumps with how easy a text is to guess.",220),(ax[1],2,"Time of one pass","Milliseconds, lower is better.",18),(ax[2],1,"Reading speed for the prompt","Words per second, higher is better.",3600)):
    for name,c in (("ours","#257de0"),("llama.cpp","#6b7280")):
        y=[d[name][str(n)][i] for n in x]; a.plot(x,y,"-o",color=c,lw=2.8,ms=8); a.annotate(f"{'Ours' if name=='ours' else name}  {y[-1]:,.0f}" if i!=2 else f"{'Ours' if name=='ours' else name}  {y[-1]:.1f}",(x[-1],y[-1]),(12,0),textcoords="offset points",va="center",fontsize=14,annotation_clip=False)
    if i==2: a.plot(x,need,"--",color="#8fbcf0",lw=2.4); a.annotate(f"Ours, if only the\nmemory counted  {need[-1]:.1f}",(x[-1],need[-1]),(12,0),textcoords="offset points",va="center",fontsize=13,annotation_clip=False)
    a.set_ylim(0,hi); a.set_xlim(0,8100); a.grid(axis="y",color=LINE); a.tick_params(length=0); [a.spines[s].set_visible(False) for s in ("top","right","left")]; a.set_xlabel("words already in the text",color=SOFT); a.xaxis.set_major_formatter(lambda v,_:f"{v:,.0f}"); a.yaxis.set_major_formatter(lambda v,_:f"{v:,.0f}")
    a.set_title(title+"\n",loc="left",fontsize=19,fontweight="bold"); a.text(0,1.03,under,transform=a.transAxes,color=SOFT,fontsize=13)
f.subplots_adjust(left=.09,right=.71,top=.95,bottom=.045,hspace=.38); f.savefig(B/"train/arena/phone/10_long_texts.png",dpi=120); print([round(v,2) for v in need])
o,l=d["ours"],d["llama.cpp"]; print("per 1,000 words more: ours %.3f ms, llama.cpp %.3f, memory alone %.3f"%tuple([np.polyfit(np.array(x)/1000,[q[str(n)][2] for n in x],1)[0] for q in (o,l)]+[36864*1000/504e9*1e3]))
