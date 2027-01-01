"""quick.py ROUNDS NAME... : about a minute. Reads four long prompts and writes 96 words for 6 invented questions, engines in turns. For kernels, not drafters."""
import sys, json, pathlib, statistics as st, numpy as np
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R/"windows/bench")); import run
rounds=int(sys.argv[1]); names=sys.argv[2:]; F=json.load(open(R/"build/fresh.json")); words=sum(F,[])*8; W=run.prompts()["warmup"]
LONG=[words[k*37:k*37+n] for k,n in enumerate((512,1024,2048,3000))]; got={n:[] for n in names}; text={}
for r in range(rounds):
    for n in names if r%2==0 else names[::-1]:
        e=run.Engine(H/n); e.generate(W,8); e.generate(W,8); out=[]; a=b=c=d=p=0
        for ids in LONG: t,t0,ts=e.generate(ids,4); a+=len(ids); b+=ts[0]-t0; out.append(t)
        for ids in F[18:24]: t,_,ts=e.generate(ids,96); c+=95; d+=ts[-1]-ts[0]; p+=int((np.diff(ts)>.0015).sum()); out.append(t)
        e.close(); got[n].append((a/b,c/d,1e3*d/p)); text[n]=out
base=[st.median(x[i] for x in got[names[0]]) for i in range(3)]
for n in names:
    v=[st.median(x[i] for x in got[n]) for i in range(3)]
    print(f"{n:10} reading {v[0]:7.1f} tok/s {100*(v[0]/base[0]-1):+5.2f}% | writing {v[1]:6.1f} tok/s {100*(v[1]/base[1]-1):+5.2f}%, {v[2]:.3f} ms per pass | {sum(x==y for x,y in zip(text[n],text[names[0]]))}/{len(text[n])} same | rounds {[round(x[0]) for x in got[n]]} {[round(x[1],1) for x in got[n]]}")
