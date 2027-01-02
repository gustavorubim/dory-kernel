"""Explain the pass-count change on development data, at fixed output positions."""
from collections import Counter
import json
from common import HERE
from panels import ARMS
from play import verify_passes
from shard import phases
from validation import check


def analyze(tasks):
    counts={key:Counter() for key in ("phase","turn","position")}
    total=credit=accepted=passes=0
    for task in tasks:
        for req in task["requests"]:
            tokens=req["out"]
            verify_passes(tokens,req["passes"])
            total+=len(tokens)-1
            parts=list(phases(tokens))
            turn="tool_result" if req["step"] else "followup" if req["turn"] else "initial"
            for p in req["passes"]:
                passes+=1
                accepted+=p["accepted"]
                first=p["pass"]
                stop=first+p["delivered"]-1
                assert stop<len(tokens) and p["delivered"]-1<=p["accepted"]<=p["delivered"]
                for idx in range(first,stop+1):
                    pos=len(req["prompt"])+idx
                    keys=dict(phase=parts[idx],turn=turn,position="short" if pos<1024 else
                              "medium" if pos<2048 else "long")
                    for axis,key in keys.items():
                        counts[axis][key,"tokens"]+=1
                        counts[axis][key,"endings"]+=int(idx==stop)
                    if idx!=stop:
                        assert tokens[idx]==p["pick"][idx-first]
                        credit+=1
    assert credit+passes==total and accepted>=credit
    groups={}
    for axis,counter in counts.items():
        groups[axis]={k:dict(tokens=counter[k,"tokens"],endings=counter[k,"endings"])
                      for k in sorted(set(k for k,_ in counter))}
        assert sum(v["endings"] for v in groups[axis].values())==passes
    return dict(passes=passes,accepted=accepted,decoded=total,extra=credit,groups=groups)


def panel(tag,names=ARMS):
    reference,_=check(tag+"-R")
    records={}
    for key in names:
        rows,_=check(tag+"-"+key,reference)
        records[key]=r=analyze(rows)
        for axis,group in r["groups"].items():
            control=records["R"]["groups"][axis]
            for part,values in group.items():
                assert control[part]["tokens"]==values["tokens"]
                values["passes_saved"]=control[part]["endings"]-values["endings"]
            assert sum(v["passes_saved"] for v in group.values())==records["R"]["passes"]-r["passes"]
        print(tag,key,r["passes"],{k:v["passes_saved"] for k,v in r["groups"]["phase"].items()})
    return records


if __name__=="__main__":
    result={k:panel(k) for k in ("dev","multi")}
    with (HERE/"attribution.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
