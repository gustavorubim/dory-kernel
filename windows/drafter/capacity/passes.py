"""passes.py NAME... : how many passes each of the judge's speed questions takes. For understanding a verdict, not for choosing a drafter."""
import sys, pathlib, numpy as np
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R/"windows/bench")); import run as j
P=j.prompts(); n=j.CFG["generate_tokens"]; rows={}
for name in sys.argv[1:]:
    e=j.Engine(H/name); e.generate(P["warmup"],8); rows[name]=[int((np.diff(e.generate(p["ids"],n)[2])>.0015).sum()) for p in P["speed"]]; e.close()
print("words each:",n,"| questions:",[p.get("name",p.get("id","?")) for p in P["speed"]])
for k,v in rows.items(): print(f"{k:10}",v,"total",sum(v),"words per pass %.3f"%((n-1)*len(v)/sum(v)), "%+.1f%%"%(100*(sum(rows[sys.argv[1]])/sum(v)-1)))
