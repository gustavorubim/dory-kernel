"""tps.py OUT.png [059=VALUE...] : official tokens per second of both engines, step by step. For a phone."""
import json, re, sys, pathlib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parents[3]; INK,SOFT,GRID="#191919","#666666","#e6e6e6"; BLUE,ORANGE="#257de0","#f47230"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK,"xtick.color":SOFT,"ytick.color":SOFT})
cpp=[]
for l in open(R/"windows/experiments/ledger.jsonl",encoding="utf-8"):
    d=json.loads(l)
    if d["verdict"]=="merge": cpp.append((d["id"],d["metrics"]["decode"]))
base=[json.loads(l) for l in open(R/"windows/experiments/ledger.jsonl",encoding="utf-8")]; llama=[d for d in base if d["verdict"]=="baseline"][-1]["metrics"]["decode"]
asm=[]
for p in sorted((R/"windows/asm/derived/experiments").glob("D0*.md")):
    s=p.read_text(encoding="utf-8")
    if "**MERGE**" in s and (m:=re.search(r"Decode tokens/s \| ([\d.]+) \| ([\d.]+)",s)): asm.append((p.name[:4],float(m[2])))
f,(a,b)=plt.subplots(2,1,figsize=(9,13),gridspec_kw={"hspace":.33,"height_ratios":[1.25,1]})
a.plot(range(len(cpp)),[v for _,v in cpp],color=BLUE,lw=2.4,marker="o",ms=5); a.axhline(llama,color=SOFT,lw=1.5,ls="--"); a.text(len(cpp)-1,llama+6,f"llama.cpp {llama:.0f}",ha="right",color=SOFT)
for i,v in enumerate(cpp):
    if v[0] in("001","007","021","026","057"): a.annotate(f"{v[0]}: {v[1]:.0f}",(i,v[1]),textcoords="offset points",xytext=(-6,10),ha="right",fontsize=13)
a.set_ylim(0,345); a.set_title("C++ engine: every merged experiment",loc="left",fontsize=15)
tail=[c for c in cpp if c[0]>="041"]; both=[*tail]; b.plot(range(len(tail)),[v for _,v in tail],color=BLUE,lw=2.4,marker="o",ms=6,label="C++ and CUDA"); k=next(i for i,c in enumerate(tail) if c[0]=="055")
b.plot(range(k,k+len(asm)+1),[tail[k][1]]+[v for _,v in asm],color=ORANGE,lw=2.4,marker="o",ms=6,label="Assembly, started from 055")
b.annotate(f"057: {tail[-1][1]:.0f}",(len(tail)-1,tail[-1][1]),textcoords="offset points",xytext=(4,12),fontsize=13); b.annotate(f"{asm[-1][0]}: {asm[-1][1]:.0f}",(k+len(asm),asm[-1][1]),textcoords="offset points",xytext=(-4,10),ha="right",fontsize=13)
d=next(i for i,v in enumerate(asm) if v[0]=="D010"); b.annotate("D010: the PC ran slower\nthat hour, old engine too",(k+1+d,asm[d][1]),textcoords="offset points",xytext=(14,2),fontsize=12.5,color=SOFT); b.set_ylim(288,318); b.set_title("The last steps, both engines (axis starts at 288)",loc="left",fontsize=15); b.legend(frameon=False,loc="lower right")
for x in (a,b): x.grid(axis="y",color=GRID,lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_xticks([]); [q.set_visible(False) for q in x.spines.values()]; x.set_xlabel("Merged experiments, in order",color=SOFT)
f.text(.03,.965,"Tokens per second, official judge",fontsize=21,fontweight="bold"); f.text(.03,.94,"One RTX 4070, one request at a time. Medians vary by about 1% from day to day.",color=SOFT,fontsize=13)
f.subplots_adjust(left=.08,right=.96,top=.895,bottom=.05); f.savefig(sys.argv[1],dpi=110); print(llama,cpp[-1],asm)
