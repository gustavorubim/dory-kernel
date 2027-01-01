"""make_more.py : more questions by real people from the same four public sets as windows/drafter/data/make_real.py, only ones that were not used yet.
Writes real/real4.bin and real/real5.bin. None shares 12 tokens in a row with the benchmark or with the exam."""
import json, gzip, random, pathlib, collections, numpy as np
from tokenizers import Tokenizer
R=next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir()); S=R/"build/sets"; O=R/"build/real"
tok=Tokenizer.from_file(str(R/"models/Dory2.0-4B-NVFP4/tokenizer.json"))
rng=random.Random(20270101); AT=len(tok.encode("<|im_start|>user\n",add_special_tokens=False).ids)
def lists(p):
    a=np.fromfile(p,"<i4"); at=0
    while at<len(a): yield a[at+1:at+1+a[at]].tolist(); at+=1+a[at]
def runs(ids): return {tuple(ids[i:i+12]) for i in range(3,len(ids)-7-12)}
banned=set()
def walk(x):
    if isinstance(x,dict):
        if isinstance(x.get("ids"),list): banned.update(runs(x["ids"]))
        for v in x.values(): walk(v)
    elif isinstance(x,list) and x and not isinstance(x[0],int): [walk(v) for v in x]
walk(json.load(open(R/"bench/prompts.json",encoding="utf-8")))
for q in lists(O/"exam.bin"): banned|=runs(q)
used={tuple(q) for f in("exam","real0","real1_all","real2","real3") for q in lists(O/f"{f}.bin")}; print(len(banned),"runs banned,",len(used),"questions used before")
kinds=collections.defaultdict(list)
for l in gzip.open(S/"oasst2/ready.messages.jsonl.gz","rt",encoding="utf-8"):
    m=json.loads(l); lab={k:v["value"] for k,v in (m.get("labels") or {}).items()}
    if m["role"]!="prompter" or m.get("deleted") or m.get("synthetic") or m.get("review_result") is False: continue
    if any(lab.get(k,0)>=.3 for k in ("spam","pii","not_appropriate","hate_speech","sexual_content","toxicity","violence")) or lab.get("quality",.5)<.4: continue
    later=bool(m.get("parent_id"))          # a later question of a conversation, only if it can stand alone
    if later and len(m["text"])<60: continue
    kinds[("later_" if later else "chat_")+("en" if m["lang"]=="en" else "other")].append(m["text"])
D=[json.loads(l) for l in open(S/"dolly/dolly.jsonl",encoding="utf-8")]
kinds["given_text"]=[d["instruction"].strip()+"\n\n"+d["context"].strip() for d in D if d["context"].strip()]
kinds["tasks"]=[d["instruction"].strip() for d in D if not d["context"].strip()]
kinds["maths"]=[json.loads(l)["question"] for l in open(S/"gsm8k/train.jsonl",encoding="utf-8")]
ready={}
for k,qs in kinds.items():
    rng.shuffle(qs); qs=[q for q in qs if len(q)>=12]
    enc=tok.encode_batch([f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n" for q in qs],add_special_tokens=False); ok=[]; n=collections.Counter()
    for e in enc:
        t=tuple(e.ids)
        if len(t)>420: n["too long"]+=1
        elif t in used: n["used"]+=1
        elif runs(t)&banned: n["too close"]+=1
        else: used.add(t); ok.append(e.ids)
    ready[k]=ok; print(f"{k:12} {len(qs):6} found, {len(ok):5} new, {dict(n)}")
SHARE={"chat_en":.20,"later_en":.16,"chat_other":.06,"later_other":.04,"given_text":.20,"tasks":.20,"maths":.14}
out=[]
for k,s in SHARE.items(): out+=[(k,x) for x in ready[k][:round(9000*s)]]
rng.shuffle(out); half=len(out)//2
for name,part in(("real4",out[:half]),("real5",out[half:])):
    with open(O/f"{name}.bin","wb") as f:
        for _,x in part: np.array([len(x)]+x,dtype="<i4").tofile(f)
    print(name,len(part),dict(collections.Counter(k for k,_ in part)))
