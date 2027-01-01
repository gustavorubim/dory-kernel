"""Select unused local training prompts, with exclusions before generating teacher data.

This uses the four local sources and quality filters of the earlier capacity study.
It reads the evaluation inputs solely to reject duplicates. No labels, scoring,
report text or benchmark performance enters the selection.
"""
import argparse
import collections
import gzip
import json
import os
import random
import numpy as np
from common import HERE, AGENT, ROOT, BUILD, NIGHT, digest
os.environ["TOKENIZERS_PARALLELISM"]="false"
from tokenizers import Tokenizer

SETS = BUILD / "sets"
REAL = BUILD / "real"
MAXIMUM = 4800
MIX = {"chat_en":.20,"later_en":.16,"chat_other":.06,"later_other":.04,
       "given_text":.20,"tasks":.20,"maths":.14}
BINARY = NIGHT / "new.bin"


def lists(file):
    values=np.fromfile(file,"<i4")
    i=0
    while i<len(values):
        n=int(values[i])
        assert 0 < n <= 4096 and i+1+n<=len(values)
        yield tuple(values[i+1:i+1+n].tolist())
        i+=1+n


def runs(ids):
    return (tuple(ids[j:j+12]) for j in range(len(ids)-11))


def candidates():
    with gzip.open(SETS/"oasst2/ready.messages.jsonl.gz","rt",encoding="utf-8") as f:
        for line in f:
            m=json.loads(line)
            if m["role"]!="prompter" or m.get("deleted") or m.get("synthetic") or m.get("review_result") is False:
                continue
            labels={k:v["value"] for k,v in (m.get("labels") or {}).items()}
            if labels.get("quality",.5)<.4 or any(labels.get(k,0)>=.3 for k in
                    ("spam","pii","not_appropriate","hate_speech","sexual_content","toxicity","violence")):
                continue
            later=bool(m.get("parent_id"))
            if later and len(m["text"])<60:
                continue
            yield ("later_" if later else "chat_")+("en" if m["lang"]=="en" else "other"), m["text"]
    with (SETS/"dolly/dolly.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            question=row["instruction"].strip()
            context=row["context"].strip()
            yield ("given_text",question+"\n\n"+context) if context else ("tasks",question)
    with (SETS/"gsm8k/train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            yield "maths",json.loads(line)["question"]


def select(save):
    tokenizer=Tokenizer.from_file(str(ROOT / "models/Dory2.0-4B-NVFP4/tokenizer.json"))
    def encode(text):
        return tuple(tokenizer.encode(text,add_special_tokens=False).ids)
    head="<|im_start|>user\n"
    tail="<|im_end|>\n<|im_start|>assistant\n<think>\n"
    left,right=len(encode(head)),len(encode(tail))
    # A 12-token run of question content may not appear anywhere in a protected prompt.
    blocked, entire = set(),set()
    def exclude(ids):
        blocked.update(runs(ids))
        entire.add(tuple(ids))
    def walk(obj):
        if isinstance(obj,dict):
            if isinstance(obj.get("ids"),list):
                exclude(obj["ids"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj,list) and obj and not isinstance(obj[0],int):
            for v in obj:
                walk(v)
    walk(json.loads((ROOT/"bench/prompts.json").read_text(encoding="utf8")))
    for ids in lists(REAL/"exam.bin"):
        exclude(ids)
    for name in ("dev","confirm"):
        for q in (AGENT/f"{name}.txt").read_text(encoding="utf8").splitlines():
            exclude(encode(head+q+tail))
    from lab import SOURCES
    for source in SOURCES[:3]:
        a=np.fromfile(source.with_suffix(".tokens"),"<i4")
        at=count=0
        while at+2<len(a):
            n,prompt=map(int,a[at:at+2])
            if at+n+2>len(a):
                break
            assert n>=prompt>0
            ids=tuple(a[at+2:at+2+prompt].tolist())
            if count%50 in (0,25):
                exclude(ids)
            else:
                entire.add(ids)
            count+=1
            at+=n+2
    for file in REAL.glob("real*.bin"):
        entire.update(lists(file))
    seen=set()
    choices=collections.defaultdict(list)
    report=collections.Counter()
    for kind,text in candidates():
        if len(text)<12:
            continue
        normal=" ".join(text.casefold().split())
        ids=encode(head+text+tail)
        if len(ids)>420:
            report["too_long"]+=1
        elif ids in entire or normal in seen:
            report["duplicates"]+=1
        elif any(x in blocked for x in runs(ids[left:-right])):
            report["excluded_overlap"]+=1
        else:
            choices[kind].append(ids)
            report["available"]+=1
        entire.add(ids)
        seen.add(normal)
    rng=random.Random(17012027)
    # Keep the previous proportions where possible. Redistribute at most to
    # twice the original group quota. Do not duplicate scarce groups.
    selected=[]
    for k,v in MIX.items():
        rng.shuffle(choices[k])
        n=round(MAXIMUM*v)
        selected.extend((k,t) for t in choices[k][:n])
    extra=[(k,t) for k,v in MIX.items() for t in choices[k][round(MAXIMUM*v):round(2*MAXIMUM*v)]]
    rng.shuffle(extra)
    selected.extend(extra[:max(0,MAXIMUM-len(selected))])
    rng.shuffle(selected)
    report=dict(screening=report,available={k:len(choices[k]) for k in MIX},
                count=len(selected),used=collections.Counter(k for k,t in selected))
    assert len({t for k,t in selected})==len(selected)
    assert all(not any(x in blocked for x in runs(t[left:-right])) for k,t in selected)
    if save:
        assert selected and not BINARY.exists()
        with BINARY.open("xb") as f:
            for k,t in selected:
                np.asarray((len(t),*t),"<i4").tofile(f)
        assert list(lists(BINARY))==[t for _,t in selected]
        report["sha256"]=digest(BINARY)
        (HERE/"fresh.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    select(p.parse_args().save)
