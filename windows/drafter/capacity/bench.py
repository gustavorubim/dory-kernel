"""bench.py ROUNDS NAME[=PATH]... : decode speed of engines on the same questions, in turns: 24 invented ones, 24 by real people (exam), and the kinds of
the judge's speed questions are left out on purpose. Prints tokens per second, words per pass, ms per pass, and texts equal to the first engine's."""
import sys, json, pathlib, statistics as st, numpy as np
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R/"windows/bench")); import run
rounds=int(sys.argv[1]); names=[a.split("=")[0] for a in sys.argv[2:]]; path={a.split("=")[0]:(a.split("=",1)[1] if "=" in a else str(H/a.split("=")[0])) for a in sys.argv[2:]}
fresh=json.load(open(R/"build/fresh.json")); raw=np.fromfile(R/"build/real/exam.bin","<i4"); exam=[]; at=0
while at<len(raw): n=int(raw[at]); exam.append(raw[at+1:at+1+n].tolist()); at+=1+n
Q={"invented":fresh[:24],"real people":exam[5::18][:24]}; W=run.prompts()["warmup"]; got={(n,k):[] for n in names for k in Q}; text={}
for r in range(rounds):
    for n in names if r%2==0 else names[::-1]:
        e=run.Engine(path[n]); e.generate(W,16)
        for k,P in Q.items():
            words=passes=0; took=0; out=[]
            for ids in P: toks,_,t=e.generate(ids,128); g=np.diff(t); words+=len(toks)-1; passes+=int((g>.0015).sum()); took+=t[-1]-t[0]; out.append(toks)
            got[n,k].append((words/took,words/passes,1e3*took/passes)); text[n,k]=out
        e.close()
for k,P in Q.items():
    for n in names:
        v=[st.median(x[i] for x in got[n,k]) for i in range(3)]; b=st.median(x[0] for x in got[names[0],k]); same=sum(p==q for p,q in zip(text[n,k],text[names[0],k]))
        print(f"{k:12} {n:16} {v[0]:6.1f} tok/s {100*(v[0]/b-1):+5.1f}%  {v[1]:.3f} words per pass  {v[2]:.3f} ms per pass  {same}/{len(P)} same texts")
