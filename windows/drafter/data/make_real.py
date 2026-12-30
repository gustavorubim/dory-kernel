"""make_real.py : turns the four public question sets into prompts. Only the questions are used; our model writes the answers.
Writes real/exam.bin (never trained on), and real/real0.bin, real/real1.bin (each a mix of all kinds, shuffled, so that a stop halfway keeps the mix)."""
import json, gzip, random, pathlib, collections, hashlib, numpy as np
from tokenizers import Tokenizer
R=next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir()); S=R/"build/sets"; O=R/"build/real"
tok=Tokenizer.from_file(str(R/"models/Dory2.0-4B-NVFP4/tokenizer.json"))
E=lambda q: tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n",add_special_tokens=False).ids
rng=random.Random(20261230)
# no run of 12 tokens in common with any question of the benchmark or its holdout
bench=set()
def walk(x):
    if isinstance(x,dict):
        if isinstance(x.get("ids"),list): ids=x["ids"]; [bench.add(tuple(ids[i:i+12])) for i in range(3,len(ids)-7-12)]
        for v in x.values(): walk(v)
    elif isinstance(x,list) and x and not isinstance(x[0],int): [walk(v) for v in x]
walk(json.load(open(R/"bench/prompts.json",encoding="utf-8"))); print(len(bench),"runs of 12 tokens in the benchmark")
def oasst():
    out=collections.defaultdict(list)
    for l in gzip.open(S/"oasst2/ready.messages.jsonl.gz","rt",encoding="utf-8"):
        m=json.loads(l); lab={k:v["value"] for k,v in (m.get("labels") or {}).items()}
        if m["role"]!="prompter" or m.get("parent_id") or m.get("deleted") or m.get("synthetic") or m.get("review_result") is False: continue
        if any(lab.get(k,0)>=.3 for k in ("spam","pii","not_appropriate","hate_speech","sexual_content","toxicity","violence")) or lab.get("quality",.5)<.4: continue
        out["chat_en" if m["lang"]=="en" else "chat_other"].append(m["text"])
    return out
kinds=oasst()
D=[json.loads(l) for l in open(S/"dolly/dolly.jsonl",encoding="utf-8")]
kinds["given_text"]=[d["instruction"].strip()+"\n\n"+d["context"].strip() for d in D if d["context"].strip()]
kinds["tasks"]=[d["instruction"].strip() for d in D if not d["context"].strip()]
kinds["maths"]=[json.loads(l)["question"] for l in open(S/"gsm8k/train.jsonl",encoding="utf-8")]
kinds["code"]=[json.loads(l)["text"]+rng.choice([""," Use Python."," Explain how it works."," Add a few tests."," Write it in C++."," Write it in JavaScript."]) for l in open(S/"mbpp/mbpp.jsonl",encoding="utf-8")]
seen=set(); ready={}
for k,qs in kinds.items():
    rng.shuffle(qs); ok=[]; hits=long=0
    for q in qs:
        h=hashlib.md5(" ".join(q.lower().split()).encode()).digest()
        if h in seen or len(q)<12 or len(ok)>=4200: continue
        seen.add(h); ids=E(q)
        if len(ids)>420: long+=1; continue
        if any(tuple(ids[i:i+12]) in bench for i in range(len(ids)-11)): hits+=1; continue
        ok.append(ids)
    ready[k]=ok; print(f"{k:11} {len(qs):6} found, {len(ok):5} ready, {long} too long, {hits} too close to the benchmark, {sum(map(len,ok))/len(ok):.0f} tokens on average")
SHARE={"chat_en":.36,"chat_other":.10,"given_text":.18,"tasks":.14,"maths":.12,"code":.10}
def take(n,name):
    out=[]
    for k,s in SHARE.items(): m=min(round(n*s),len(ready[k])); out+=[(k,x) for x in ready[k][:m]]; del ready[k][:m]
    rng.shuffle(out); f=open(O/name,"wb")
    for _,x in out: np.array([len(x)]+x,dtype="<i4").tofile(f)
    f.close(); print(name,len(out),"questions:",dict(collections.Counter(k for k,_ in out)))
take(440,"exam.bin"); take(4500,"real0.bin"); take(4500,"real1.bin")
