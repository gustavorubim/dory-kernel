"""both.py OUT.png : both engines with the old and the new drafter on 48 varied questions, and why four questions can miss it. For a phone."""
import sys, re, pathlib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H=pathlib.Path(__file__).resolve().parents[2]/"climb-058"; INK,SOFT,GRID="#191919","#666666","#e6e6e6"; BLUE,ORANGE,GREY="#257de0","#f47230","#c9d1d9"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK,"xtick.color":SOFT,"ytick.color":INK})
v={}
for l in open(H/"engines060.log",encoding="utf-8"):
    if m:=re.match(r"(invented|real people)\s+(\S+)\s+([\d.]+) tok/s",l): v[m[1],m[2]]=float(m[3])
f,ax=plt.subplots(3,1,figsize=(9,14.5),gridspec_kw={"height_ratios":[1,1,.62],"hspace":.42})
rows=[("base","C++ 057, on main",GREY),("more","C++ with 059 and the new drafter",BLUE),("asm029","Assembly D029, on main",GREY),("asm_more","Assembly with the new drafter",ORANGE)]
for x,k,t in ((ax[0],"invented","24 invented questions"),(ax[1],"real people","24 questions by real people")):
    for i,(n,l,c) in enumerate(rows):
        y=v[k,n]; b=v[k,"base" if i<2 else "asm029"]; x.barh(i,y,color=c,height=.62); x.text(y-3,i,f"{y:.0f}",va="center",ha="right",fontsize=15,fontweight="bold",color="white" if c!=GREY else INK)
        if i%2: x.text(y+3,i,f"{100*(y/b-1):+.1f}%",va="center",fontsize=15)
    x.axvline(64,color=SOFT,lw=1.5,ls="--"); x.text(66,-.52,"llama.cpp 64*",color=SOFT,fontsize=12.5,va="bottom"); x.set_yticks(range(4),[r[1] for r in rows]); x.invert_yaxis(); x.set_xlim(0,310); x.set_xticks([]); x.tick_params(length=0); x.set_title(t+", tokens per second",loc="left",fontsize=15,pad=20); [q.set_visible(False) for q in x.spines.values()]
x=ax[2]; data=[("The judge's 4 questions",123,123),("48 varied questions",1801,1717)]
for i,(l,a,b) in enumerate(data): g=100*(a/b-1); x.barh(i,g,color=ORANGE,height=.5); x.text(g+.1,i,f"{a:,} → {b:,} passes  ({g:+.1f}%)",va="center",fontsize=14)
x.axvline(0,color=SOFT,lw=1); x.set_yticks(range(2),[d[0] for d in data]); x.invert_yaxis(); x.set_xlim(0,10); x.set_xticks([]); x.tick_params(length=0); x.set_title("Fewer passes for the same text, by set of questions",loc="left",fontsize=15); [q.set_visible(False) for q in x.spines.values()]
f.text(.03,.968,"The new drafter speeds up both engines",fontsize=21,fontweight="bold"); f.text(.03,.945,"All 48 texts are identical. 128 words each, median of 3 rounds. *Measured on the judge's questions.",color=SOFT,fontsize=12.5)
f.subplots_adjust(left=.36,right=.97,top=.885,bottom=.03); f.savefig(sys.argv[1],dpi=110); print(v)
