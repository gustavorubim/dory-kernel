"""lengths.py NAME... : milliseconds to read prompts of many lengths (median of 3), to see what the rounding to 32 tokens costs."""
import sys, json, pathlib, statistics as st
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R/"windows/bench")); import run
words=sum(json.load(open(R/"build/fresh.json")),[])*8; W=run.prompts()["warmup"]; N=[8,12,16,24,32,33,40,48,56,64,65,80,96,100,128,160,192,200,256,257,320,384,512,513,600]
rows={}
for name in sys.argv[1:]:
    e=run.Engine(H/name); e.generate(W,8); e.generate(W,8); rows[name]=[st.median((lambda o:o[2][0]-o[1])(e.generate(words[k*91+n:k*91+2*n],1)) for k in range(3))*1e3 for n in N]; e.close()
print("tokens "+"".join(f"{n:7}" for n in N)); [print(f"{k:7}"+"".join(f"{x:7.1f}" for x in v)) for k,v in rows.items()]
