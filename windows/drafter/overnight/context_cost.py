"""Measure attention costs by context and compare raw scores on development tokens only."""
import argparse
from collections import defaultdict
import json
import os
import re
import subprocess as sp
import sys
import threading
import numpy as np
from common import HERE, ROOT, BUILD, NIGHT, remaining, digest
from play import cool
from stage import MODEL
from port063 import bench

BASE = ROOT/"worktrees/win-063-column-ranges"
EXE = "windows/build/dory.exe"
DATA = BUILD/"fresh.json"
CONTROL = "cba2912d5db292084853d37074daa2ee335480f6cafefb0a0a289682bacdf8ff"
FRESH = "3b0e6d736e31802f757fe4180a274f4e52524210e9716332c34741fd90aff450"


def inputs():
    assert digest(BASE/EXE)==CONTROL and digest(DATA)==FRESH
    messages = json.loads(DATA.read_text())
    words = sum(messages,[])*8
    assert len(words)>=4608 and all(0<=x<131072 for x in words)
    return words


def aggregate(log):
    groups = defaultdict(list)
    for line in log.splitlines():
        m = re.match(r"(\d+) passes of (\d+) kcycles for (\d+) tokens",line)
        if m:
            n,total,t = map(int,m.groups())
            row = dict(count=n, kcycles=total, attention=0)
            groups[t].append(row)
            continue
        m = re.match(r"\s*[\d.]+%\s+(\d+) kcycles\s+\d+ x\s+\d+ cycles\s+(.*)",line)
        if m and "attention" in m[2]:
            row["attention"] += int(m[1])
    batch={}
    for size,rows in groups.items():
        count=sum(r["count"] for r in rows)
        batch[size]=dict(count=count,rows=rows,**{k:sum(r[k]*r["count"] for r in rows)/count for k in ("kcycles","attention")})
    assert len(batch[4]["rows"])==3 and batch[4]["attention"]>0
    return batch


def profile(tree, label, reuse=False):
    words = inputs()
    report = dict(binary=digest(tree/EXE), fixture=FRESH, samples={})
    for size in (48,512,2048,3880):
        logs = NIGHT/f"{label}-{size}.log"
        if reuse:
            report["samples"][size] = aggregate(logs.read_text())
            continue
        if remaining()<3900:
            raise TimeoutError("leave room to finish")
        cool()
        reqs = [dict(op="generate",prompt=words[i:i+size],n=144) for i in (0,173,381)]
        outcome = sp.run([str(tree/EXE),"--model",str(MODEL),"--loops","2","--ctx","4096"],
            input="".join(json.dumps(q)+"\n" for q in reqs), env={**os.environ,"DORY_PROFILE":"1"},
            cwd=ROOT,capture_output=True,text=True,check=True,timeout=180)
        with logs.open("x") as f:
            f.write(outcome.stderr)
        batch = aggregate(outcome.stderr)
        report["samples"][size] = batch
        print(label,size,batch[4],round(100*batch[4]["attention"]/batch[4]["kcycles"],2),flush=True)
    return report


def raw(tree):
    words = inputs()
    ref = []
    report = dict(control=CONTROL, candidate=digest(tree/EXE), fixture=FRESH, requests=0,
                  positions=0, values=0, different_bits=0, top1_mismatch=0, max_abs=0.,greedy=0)
    lengths = (1,2,3,4,5,6,7,8,9,12,16,24,31,32,33,40,48,63,64,65,127,248,255,256,257,
               260,261,262,263,264,265,511,512,513,520,521,1024,2053,3847,4096)
    for current in (BASE,tree):
        cool()
        e = bench.Engine(current)
        watchdog = threading.Timer(300,e.p.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            for idx,n in enumerate(lengths):
                pos = sorted(set([0,n//2,n-1,*range(max(0,n-8),n),*[j for j in (255,256,257,511,512) if j<n]]))
                scores = e.logits(words[:n],pos)
                assert scores.shape == (len(pos),131072) and np.isfinite(scores).all()
                if current==BASE:
                    ref.append(scores)
                else:
                    old = ref[idx]
                    report["requests"] += 1
                    report["positions"] += len(pos)
                    report["values"] += scores.size
                    report["different_bits"] += int(np.count_nonzero(old.view("u4")!=scores.view("u4")))
                    report["top1_mismatch"] += int(np.count_nonzero(old.argmax(1)!=scores.argmax(1)))
                    report["max_abs"] = max(report["max_abs"],float(np.max(np.abs(old-scores))))
            replies=[e.generate(words[139:139+n],min(96,4096-n))[0] for n in (1,16,33,64,65,263,512,2024,3999,4095)]
            if current==BASE:
                expected = replies
            else:
                assert expected == replies
                report["greedy"] = sum(map(len,replies))
        finally:
            watchdog.cancel()
            e.close()
            e.log.close()
    print(report,flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["profile","raw","aggregate"])
    parser.add_argument("label")
    parser.add_argument("--tree")
    a=parser.parse_args()
    assert a.label.isalnum()
    tree=(ROOT/"worktrees"/a.tree).resolve() if a.tree else BASE
    assert tree.parent == (ROOT/"worktrees").resolve()
    assert a.action!="raw" or tree!=BASE
    out=HERE/f"{a.action}-{a.label}.json"
    if out.exists():
        raise FileExistsError(out)
    report=raw(tree) if a.action=="raw" else profile(tree,a.label,a.action=="aggregate")
    with out.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    assert not report.get("different_bits",0)
