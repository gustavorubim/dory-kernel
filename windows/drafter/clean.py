"""clean.py : does any training question contain a benchmark question? Compares runs of 12 tokens, without the chat format around them."""
import json, pathlib, numpy as np
R=str(next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir())); B=json.load(open(R+"/bench/prompts.json"))
def texts(name):
    a=np.fromfile(name+".tokens","<i4"); at=0
    while at+2<len(a) and at+2+a[at]<=len(a): yield a[at+2:at+2+a[at+1]].tolist(); at+=2+a[at]
def lists(name):
    a=np.fromfile(name,"<i4"); at=0
    while at<len(a): yield a[at+1:at+1+a[at]].tolist(); at+=1+a[at]
bench={}
for kind,qs in B.items():
    if isinstance(qs,list):
        for q in qs:
            if isinstance(q,dict) and "ids" in q:
                for i in range(3,len(q["ids"])-7-12): bench.setdefault(tuple(q["ids"][i:i+12]),kind+" "+str(q.get("name")))
print(len(bench),"runs of 12 tokens in the benchmark's questions")
for name,it in [("old",texts("batch/data")),("big0",texts("batch4/big0")),("big1",texts("batch4/big1"))]+[(f"part{k}, not answered yet",lists(f"batch4/part{k}.bin")) for k in range(2,6)]+[(f"real{k}",lists(f"real/real{k}.bin")) for k in range(2)]:
    n=hit=0; which={}
    for t in it:
        n+=1; h={bench[x] for i in range(len(t)-11) if (x:=tuple(t[i:i+12])) in bench}
        if h: hit+=1
        for x in h: which[x]=which.get(x,0)+1
    print(f"{name}: {n} questions, {hit} share 12 tokens in a row with the benchmark",which)

exam={}
for t in lists("real/exam.bin"):
    for i in range(3,len(t)-7-12): exam[tuple(t[i:i+12])]=1
for k in range(2):
    q=list(lists(f"real/real{k}.bin")); print(f"real{k}: {sum(any(tuple(t[i:i+12]) in exam for i in range(3,len(t)-7-12)) for t in q)} of {len(q)} questions share 12 tokens in a row with the exam")
