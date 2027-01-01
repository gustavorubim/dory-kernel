"""final.py OUT.png : where both engines stand at the end of 31 December 2026. For a phone."""
import sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK,SOFT="#191919","#666666"; GRAY,LB,B,LO,O="#9aa7b4","#a9cdf4","#257de0","#f9bf9f","#f47230"
plt.rcParams.update({"font.family":"Segoe UI","font.size":14,"text.color":INK,"xtick.color":SOFT,"ytick.color":INK})
P=[("Writing, judge's questions",[("llama.cpp",64.2,GRAY),("C++ at 2 p.m. (057)",303.6,LB),("C++ now (061)",311.0,B),("Assembly D029",311.9,LO),("Assembly, new branch*",311.3,O)]),
("Writing, 48 other questions",[("C++ at 2 p.m. (057)",250.1,LB),("C++ now (061)",262.8,B),("C++ 062, not merged",266.6,B),("Assembly D029",254.4,LO),("Assembly, new branch*",266.9,O)]),
("Writing, judge's holdout questions",[("llama.cpp",65.5,GRAY),("C++ 055, last night",205.6,LB),("C++ now (061)",217.9,B)]),
("Reading prompts, judge's questions",[("llama.cpp",1717.6,GRAY),("C++ at 2 p.m. (057)",2171.0,LB),("C++ now (061)",2386.8,B),("Assembly D029",2289.0,LO),("Assembly, new branch*",2414.1,O)])]
f,axes=plt.subplots(4,1,figsize=(9,16),gridspec_kw={"height_ratios":[len(r)+.3 for _,r in P],"hspace":.34})
for x,(t,r) in zip(axes,P):
    m=max(v for _,v,_ in r)
    for i,(l,v,c) in enumerate(r): x.barh(i,v,color=c,height=.62); x.text(v+m*.012,i,f"{v:,.0f}",va="center",fontsize=14)
    x.set_yticks(range(len(r)),[l for l,_,_ in r]); x.invert_yaxis(); x.set_xlim(0,m*1.1); x.set_xticks([]); x.tick_params(length=0); [s.set_visible(False) for s in x.spines.values()]; x.set_title(t,loc="left",fontsize=15.5,fontweight="bold",x=-.42)
f.text(.03,.972,"Tokens per second, end of 31 December",fontsize=21,fontweight="bold")
f.text(.03,.952,"One RTX 4070, one request at a time, exact output. Longer is better.",color=SOFT,fontsize=13)
f.text(.03,.014,"* D029 with 061's and 062's prompt kernels. Judge's questions: with 061's drafter, measured with the judge's\nfunctions, no ledger row. 48 questions: with 062's drafter. They are averages of 24 invented and 24 real ones.",color=SOFT,fontsize=12)
f.subplots_adjust(left=.32,right=.97,top=.915,bottom=.06); f.savefig(sys.argv[1],dpi=110)
