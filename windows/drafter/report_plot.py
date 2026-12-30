"""report_plot.py : the day in one picture for a phone, phone/12_report.png. Speeds from engine_test.json, gains from ledger.jsonl and seven_score.txt."""
import json, re, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, climb as C
INK,SOFT,LINE,BLUE,LIGHT,GREY="#1f2430","#6b7280","#e5e7eb","#257de0","#a9cdf5","#b1b5be"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"axes.edgecolor":LINE,"text.color":INK,"xtick.color":INK,"ytick.color":INK})
t=json.load(open(C.A/"engine_test.json"))["rows"]; led={json.loads(l)["name"]:json.loads(l)["gain"] for l in open(C.A/"ledger.jsonl")}
led.update({k:v["gain"] for k,v in json.load(open(C.A/"again.json")).items()})
s=open(C.A/"seven_score.txt").read().split("odds2")[0]; score=lambda n: float(re.search(n+r"\s+up to 7: ([\d.]+)",s)[1]); three=float(re.search(r"seven_all\s+up to 3: ([\d.]+)",s)[1])
f,ax=plt.subplots(2,1,figsize=(9,17),gridspec_kw={"height_ratios":[1.4,1.75]})
def look(a,title,under):
    for k in ("top","right","left","bottom"): a.spines[k].set_visible(False)
    a.tick_params(length=0); a.set_title(title+"\n",loc="left",fontsize=20,fontweight="bold",x=0); a.text(0,1.02,under,transform=a.transAxes,color=SOFT,fontsize=13)
a=ax[0]; y=0; ticks=[]
for r in t:
    ticks.append((y+1,r["what"].replace("4 of the judge's speed test","The judge's\nquestions").replace("24 by real people","Questions by\nreal people").replace("24 invented by the model","Questions invented\nby the model")))
    for n,(v,c,l) in enumerate(((r["llama"],GREY,"llama.cpp"),(r["before"],LIGHT,"our engine now"),(r["after"],BLUE,"with the new drafter"))):
        a.barh(y+n,v,height=.86,color=c); a.text(v+3,y+n,f"{v:.0f}",va="center",fontweight="bold",fontsize=15); a.text(v+27 if v<100 else 6,y+n,l,va="center",fontsize=12.5,color="white" if c==BLUE else INK)
    y+=3.7
a.set_yticks([p for p,_ in ticks],[l for _,l in ticks]); a.invert_yaxis(); a.set_xticks([]); a.set_xlim(0,292); look(a,"Tokens per second, measured","The same 52 questions for all three, 96 tokens each.")
NAMES=[("longer","Longer training"),("seven","Blocks of seven words *"),("real_questions","Real people's questions"),("all_data","More of them"),("two_layers","A second layer"),("muon","Muon, another optimiser"),("three_layers","A third layer"),("big_hidden","Bigger hidden layer"),("wide_768","Wider network"),("dspark_deep","DSpark, 4 layers"),("diffusion_deep","Diffusion, 4 layers"),("dflash","DFlash"),("diffusion","Diffusion, 2 layers")]
led["seven"]=score("seven_all")/three-1; merged={"longer","real_questions","all_data","two_layers"}; rows=sorted(((led[k],l,k) for k,l in NAMES),reverse=True); a=ax[1]
for n,(v,l,k) in enumerate(rows):
    v*=100; a.barh(n,v,height=.72,color=BLUE if k in merged else LIGHT if k=="seven" else GREY); a.text(v+(.12 if v>=0 else -.12),n,f"{v-.001:+.1f}%".replace("-0.0","+0.0"),va="center",ha="left" if v>=0 else "right",fontsize=13.5,fontweight="bold" if k in merged else "normal")
a.axvline(0,color=SOFT,lw=1); a.set_yticks(range(len(rows)),[l for _,l,_ in rows]); a.invert_yaxis(); a.set_xticks([]); a.set_xlim(-9.6,7.4); look(a,"What each idea brought","Change of the drafter's score against the best one at that time.\nBlue: merged. Grey: not good enough.")
a.set_title("What each idea brought\n\n",loc="left",fontsize=20,fontweight="bold",x=0)
f.text(.03,.012,"* Works, but isn't in the engine yet: it needs a faster pass over eight words.",color=SOFT,fontsize=12.5)
f.subplots_adjust(left=.3,right=.97,top=.93,bottom=.04,hspace=.24)
for a in ax:
    for q in (a.title,a._left_title,*[x for x in a.texts if x.get_position()[1]==1.02 and x.get_transform()==a.transAxes]): q.set_x(-.4)
f.savefig(C.A/"phone/12_report.png",dpi=120)
