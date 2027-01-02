"""Open fresh reporting tasks only after selection is committed. Never a training input."""
import argparse
import json
import statistics
import subprocess as sp
import numpy as np
from common import HERE, LAB, ROOT, RUNS, digest
from engineering import Review, SPECS
from panels import record
import play
from play import DATA, run, load
from scenarios import chat
from stage import path
from validation import check
from replay_check import verify
from paired import summarize
from stats import vectors

FILE = HERE/"agent-selection.json"
FORMS = ("agent","general","direct")


def frozen():
    committed=sp.check_output(["git","show","HEAD:windows/drafter/overnight/agent-selection.json"],cwd=HERE)
    assert FILE.read_bytes().replace(b"\r\n",b"\n")==committed.replace(b"\r\n",b"\n")
    selection=json.loads(committed)
    key=selection["selected"]
    assert record(key)==selection["arms"][key]["sha256"]
    return key


def questions():
    rows = (HERE/"ordinary-review.txt").read_text(encoding="utf-8").splitlines()
    assert len(rows)==len(set(rows))==48
    return rows


def ordinary(words,split,index,direct=False):
    assert split=="review"
    row = questions()[index]
    end = "<think></think>" if direct else "<think>\n"
    return words.ids(chat.START+"user\n"+row+chat.END+chat.START+"assistant\n"+end)


def audit():
    from lab import SOURCES
    from workflows import Workflow
    from scenarios import FAMILIES, World
    words=chat.Words()
    texts=questions()
    schema=set()
    for i in range(40):
        o=Review("review",i)
        assert o.__dict__==Review("review",i).__dict__
        texts.extend(o.questions)
        schema.update(o.names)
    assert len(texts)==len(set(texts))==128
    assert len(schema)==4*len(SPECS)
    others=set()
    for split,count in (("train",384),("dev",40)):
        for i in range(count):
            o=Workflow(split,i)
            others.update(t["function"]["name"] for t in o.tools)
            assert not set(o.questions).intersection(texts)
    assert schema.isdisjoint(others)
    train_names={tool["function"]["name"] for i in range(len(FAMILIES["train"]))
                 for tool in World("train",i).tools}
    assert len(train_names)==48 and schema.isdisjoint(train_names)
    sequences = {tuple(words.ids(t)) for t in texts}
    spans = {s[i:i+12] for s in sequences for i in range(len(s)-11)}
    counts={}
    for k,source in enumerate([*SOURCES, LAB/"overnight/new", LAB/"turns", LAB/"overnight/varied"]):
        data=np.memmap(source.with_suffix(".tokens"),"<i4","r")
        n=0
        a=0
        while a+2<len(data):
            size=int(data[a])
            if size<=0 or a+size+2>len(data):
                break
            seq=tuple(data[a+2:a+size+2].tolist())
            assert seq not in sequences
            assert not any(seq[i:i+12] in spans for i in range(len(seq)-11)),("reporting overlap",k,n)
            n+=1
            a+=size+2
        counts[k]=n
    info=dict(queries=len(sequences),tool_names=len(schema),spans=len(spans),checks=counts,
              ordinary_sha=digest(HERE/"ordinary-review.txt"),overlap=0)
    print(info,flush=True)
    dest=HERE/"review-audit.json"
    if dest.exists():
        assert json.loads(dest.read_text())==json.loads(json.dumps(info))
    else:
        with dest.open("x") as f:
            json.dump(info,f,indent=2)
            f.write("\n")


def reference(kind):
    name=f"review-{kind}-greedy"
    assert (HERE/"review-audit.json").exists()
    assert kind in FORMS
    if (DATA/(name+".summary.json")).exists():
        rows,cfg=check(name)
        assert cfg["single"] and cfg["split"]=="review"
        return
    old = play.World, play.ordinary
    try:
        play.World,play.ordinary = Review,ordinary
        run(name,engine="trace",weights="R",split="review",kind=kind,
            count=40 if kind=="agent" else 48,limit=448 if kind=="agent" else 160,single=True,warm=True)
    finally:
        play.World,play.ordinary = old


def repeat(engine,kind,keys,count=5):
    assert 2<=len(keys)<=3 and len(keys)==len(set(keys))
    base=f"review-{kind}-greedy"
    truth,control=check(base)
    assert control["single"] and control["split"]=="review"
    assert len(truth)==(40 if kind=="agent" else 48)
    totals=vectors(truth).sum(axis=0)
    calls=verify(truth,Review,"review") if kind=="agent" else None
    series={key:[] for key in keys}
    layout=[]
    label=f"review-{engine}-{kind}"
    for i in range(count):
        order=keys if i%2==0 else keys[::-1]
        layout.append(order)
        for key in order:
            assert digest(path(engine,key).parents[1]/"src/guesser.bin")==record(key)
            name=f"{label}-{key}-{i}"
            kwargs=dict(engine=engine,weights=key,source=base,warm=True)
            src=DATA/(name+".summary.json")
            if not src.exists():
                run(name,**kwargs)
            tasks,cfg=check(name,truth)
            assert all(cfg[k]==v for k,v in kwargs.items())
            if kind=="agent":
                assert verify(tasks,Review,"review")==calls
            series[key].append(name)
    row=dict(engine=engine,kind=kind,order=layout,repeats=count,greedy=base,tasks=len(truth),
             requests=int(totals[6]),tokens=int(totals[0]+totals[6]),prompt=int(totals[5]),
             capped=sum(not r["ended"] for t in truth for r in t["requests"]),
             clipped=sum(bool(t.get("clipped")) for t in truth),different_outputs=0,comparisons={},controls={})
    if kind=="agent":
        row.update(calls=calls,rerendered_runs=count*len(keys),different_states=0)
    for a,b in ((a,b) for i,a in enumerate(keys) for b in keys[i+1:]):
        row["comparisons"][a+"-"+b]=summarize([series[a],series[b]])
    for k,names in series.items():
        rates=[json.loads((DATA/(n+".summary.json")).read_text())["rate"] for n in names]
        row["controls"][k]=dict(median=statistics.median(rates),
            spread=(max(rates)-min(rates))/statistics.median(rates))
    print(label,row["controls"],flush=True)
    row["stable"]=all(row["controls"][a]["spread"]<=.05 for a in keys[:-1])
    dest=HERE/(label+".json")
    if dest.exists():
        assert json.loads(dest.read_text())==json.loads(json.dumps(row))
    else:
        with dest.open("x") as f:
            json.dump(row,f,indent=2)
            f.write("\n")
    if not row["stable"]:
        raise SystemExit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["audit","reference","repeat"])
    parser.add_argument("--engine",choices=["cuda","asm","cuda064"],default="cuda")
    parser.add_argument("--kind",choices=FORMS,default="agent")
    args=parser.parse_args()
    winner=frozen()
    if args.action=="audit":
        audit()
    elif args.action=="reference":
        reference(args.kind)
    else:
        keys=list(dict.fromkeys(["R","D4",winner]))
        if args.engine=="cuda064":
            from current import BINARY, validate
            for name in keys:
                validate(name,check_only=True)
                assert digest(path(args.engine,name))==BINARY
        repeat(args.engine,args.kind,keys)
