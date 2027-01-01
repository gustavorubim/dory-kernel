"""close.py REFERENCE NAME... : how far the scores of all words are from the reference engine's, at every place of short prompts.
Rounding in another order moves them a little. A bug moves them a lot, and at some lengths more than at others."""
import sys, json, pathlib, numpy as np
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R/"windows/bench")); import run as j
words=sum(json.load(open(R/"build/fresh.json")),[])*8; N=[9,16,24,32,33,48,64,65,80,96,97,130]; got={}
for name in sys.argv[1:]:
    e=j.Engine(H/name); got[name]=[j.log_softmax(e.logits(words[k*300:k*300+n],list(range(n)))) for k,n in enumerate(N)]; e.close()
a=got[sys.argv[1]]; print("tokens in the prompt      "+"".join(f"{n:>9}" for n in N))
for name in sys.argv[2:]:
    b=got[name]; print(f"{name:10} mean KL e-8   "+"".join(f"{1e8*(np.exp(x)*(x-y)).sum(-1).mean():9.2f}" for x,y in zip(a,b))); print(f"{name:10} largest step  "+"".join(f"{abs(x.max(-1)-np.take_along_axis(y,x.argmax(-1)[:,None],1)[:,0]).max():9.5f}" for x,y in zip(a,b)),"| other top choices",sum(int((x.argmax(-1)!=y.argmax(-1)).sum()) for x,y in zip(a,b)),"of",sum(N))
