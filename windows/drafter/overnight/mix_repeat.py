"""Second training seed for the predeclared F vs I data comparison."""
import argparse
import json
from pathlib import Path
from common import HERE, LAB, RUNS, NIGHT, digest
from panels import comparison, record
from replay_check import verify, Workflow, World
from screen import observe, stats
from validation import check


def settings(names):
    base=inputs=hashes=None
    for name in names:
        cfg=json.loads((RUNS/f"{name}.config.json").read_text())
        args=cfg["args"]
        flags=dict(zip(args[1::2],args[2::2],strict=True))
        assert Path(flags.pop("--out"))==RUNS/name
        assert flags.pop("--seed")==name[1]
        assert flags["--steps"]=="10000"
        parts=flags.pop("--data").split(",")
        assert len(parts)==11
        assert Path(parts[-1])==(NIGHT/"varied" if name[0]=="I" else LAB/"turns")
        if base is None:
            base,inputs,hashes=flags,parts[:-1],cfg["sha256"]
            assert all(digest(Path(path))==h for path,h in hashes.items())
        assert (base,inputs,hashes)==(flags,parts[:-1],cfg["sha256"])
        assert digest(RUNS/(name+".bin"))==record(name)
    return sorted(hashes.values())


def calculate(seed):
    f,i="F"+seed,"I"+seed
    a,b=[json.loads((HERE/f"{k}.json").read_text()) for k in (f,i)]
    assert a["bytes"]==b["bytes"]
    result=dict(mixed=f,varied=i,bytes=a["bytes"],net=[record(f),record(i)],panels={})
    for kind in ("dev","multi","general","direct"):
        ref,_=check(kind+"-R")
        rows=[]
        for name in (f,i):
            t,c=check(kind+"-"+name,ref)
            assert c["source"]==kind+"-R" and c["engine"]=="trace" and c["weights"]==name and c["warm"]
            if kind in ("dev","multi"):
                verify(t,Workflow if kind=="multi" else World,"dev")
            rows.append(t)
        diff=comparison(*rows)
        result["panels"][kind]=dict(runs=[stats(t) for t in rows],change=diff)
        print(seed,kind,[z["passes"] for z in result["panels"][kind]["runs"]],
              round(100*diff["emitted"]["gain"],3),round(100*diff["decode"]["gain"],3),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("measure","check"))
    args=p.parse_args()
    if args.action=="measure":
        from reporting import frozen
        winner=frozen()
        tools=settings(["F4","I4","F5","I5"])
        for arm in ("I5","F5"):
            observe(arm,"multi")
        output=dict(frozen=winner,training_hashes=tools,comparisons=[calculate(k) for k in "45"])
        with (HERE/"mix-repeat.json").open("x") as f:
            json.dump(output,f,indent=2)
            f.write("\n")
    else:
        print(settings(["F4","I4"]))
