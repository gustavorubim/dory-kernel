"""on_judge.py TREE_A TREE_B [ROUNDS] : both engines on the questions of the judge's speed test, measured as the judge does, but nothing is recorded.
Shows each question on its own too: words per second and words per pass."""
import sys, pathlib, statistics as st, numpy as np
R=next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir()); sys.path.insert(0,str(R/"windows/bench")); import run
n=run.CFG["generate_tokens"]; P=run.prompts(); got={t:[] for t in sys.argv[1:3]}; texts={}; each={t:[] for t in got}; mem={}
for k in range(int(sys.argv[3]) if len(sys.argv)>3 else 3):
    for t in (list(got) if k%2==0 else list(got)[::-1]):
        run.cool_down(); e=run.Engine(t); e.generate(P["warmup"],8); run.trim(e.p.pid); e.generate(P["warmup"],8); took=0; row=[]; texts[t]=[]
        for p in P["speed"]:
            toks,t0,times=e.generate(p["ids"],n); s=times[-1]-times[0]; took+=s; row.append(((n-1)/s,(n-1)/int((np.diff(times)>.0015).sum()))); texts[t].append(toks); mem[t]=run.memory(e.p.pid)/1e9
        e.close(); got[t].append(len(P["speed"])*(n-1)/took); each[t].append(row)
for t in got: print(f"{t[-12:]:12} {st.median(got[t]):6.1f} tokens/s, rounds",[round(x,1) for x in got[t]],f"{mem[t]:.3f} GB |",", ".join(f"{p.get('name','?')} ({len(p['ids'])} words): {np.median([r[i][0] for r in each[t]]):.0f}/s, {np.median([r[i][1] for r in each[t]]):.2f} per pass" for i,p in enumerate(P["speed"])))
a,b=got; print(f"{100*(st.median(got[b])/st.median(got[a])-1):+.1f}%, same texts:",sum(x==y for x,y in zip(texts[a],texts[b])),"of",len(texts[a]),"| tokens per answer",n)
