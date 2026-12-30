"""study_plot.py : the diffusion study in one picture for a phone, phone/7_study.png. Tokens per second are measured for llama.cpp and today's engine,
and estimated for the rest: today's speed times the drafter's words in the time of a plain pass, on the texts kept for reports, against today's drafter."""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pipeline as P, climb as C, long_blocks as L
INK,SOFT="#1f2430","#6b7280"; plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK})
NOW,LLAMA=241.5,64.15; today=json.load(open(C.A/"runs/engine.result.json"))["kept"]        # the drafter in the engine. "prior" is the same design from the old trainer with the same number of steps
def speed(n): r=json.load(open(C.A/f"runs/{n}.result.json")); return NOW*r["kept"]/C.share(r["mb"]*1e6)/today
rows=[("llama.cpp",LLAMA,"#9ca3af"),("Our engine today",NOW,"#6b7280")]+[(l,speed(n),c) for n,l,c in (("diffusion","Diffusion, 2 layers","#f47230"),("dflash","DFlash","#00b894"),("dspark_loss","DSpark, its own loss","#c9a24a"),("diffusion_deep","Diffusion, 4 layers","#e24d8b"),("dspark","DSpark","#f2a600"),("dspark_deep","DSpark, 4 layers","#8a63d2"),("longer","Ours","#257de0"))]
base=L.run("longer","odds2",1.51,.0308,0,only=3)[0]; ours=speed("longer")
for n,label,t,e,c in (("seven_dspark","DSpark, 4 layers, 7 words",.0305,0,"#8a63d2"),("seven_ours","Ours, 7 words",.0308,.0097,"#257de0")): rows.append((label,ours*L.run(n,"odds2",1.51,t,e)[0]/base,c))
f,a=plt.subplots(figsize=(9,9.5))
for i,(l,v,c) in enumerate(rows): a.barh(i,v,color=c,height=.62); a.text(v+4,i,f"{v:.0f}",va="center",fontsize=15); print(f"{l:28} {v:.1f}")
a.set_yticks(range(len(rows)),[r[0] for r in rows]); a.invert_yaxis(); a.set_xticks([]); a.set_xlim(0,315); a.tick_params(length=0)
for s in a.spines.values(): s.set_visible(False)
f.subplots_adjust(left=.32,right=.97,top=.88,bottom=.02); f.text(.03,.955,"Can diffusion make us faster?",fontsize=20,fontweight="bold"); f.text(.03,.905,"Tokens per second. The top two are measured, the others are estimates.\nSeven words also need a faster engine pass over eight words.",color=SOFT,fontsize=13,va="center"); f.savefig(C.A/"phone/7_study.png",dpi=120)
