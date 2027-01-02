"""Token comparisons only. Preserve the failed cross-engine test and do not time a replacement."""
import itertools
import json
import os
from common import LAB, HERE, digest
from score_check import BASE, read
from investigate import original
from reporting import frozen
from play import Engine
from stage import path
from validation import check

KINDS=("general","agent","direct")
OUTPUT=LAB/"native-validation"


def teacher(tag):
    rows,_=check("review-"+tag+"-greedy")
    return [r for t in rows for r in t["requests"]]


def answers(rows):
    return [dict(out=r["out"],ended=r["ended"]) for r in rows]


def differences(ref, trial):
    delta=[]
    for i,(a,b) in enumerate(zip(ref,trial,strict=True)):
        for j,(u,v) in enumerate(itertools.zip_longest(a["out"],b["out"])):
            if u!=v:
                delta.append([i,j])
        if a["ended"]!=b["ended"]:
            delta.append([i,"stop"])
    return delta


def fresh(weights,engine,kinds,single,read_only):
    label=weights if single else "asm-"+weights
    missing=[k for k in kinds if not (OUTPUT/f"{label}-{k}.json").exists()]
    if missing and read_only:
        raise FileNotFoundError(f"Missing native traces for {label} {missing}")
    if missing:
        with Engine(engine,weights,single=single) as e:
            for k in missing:
                requests=teacher(k)
                out=answers(e.ask(r["prompt"],r["n"]) for r in requests)
                row=dict(weights=weights,engine=engine,single=single,exe=digest(path(engine,weights)),
                         sha=digest(path(engine,weights).parents[1]/"src/guesser.bin"),answers=out)
                with (OUTPUT/f"{label}-{k}.json").open("x") as f:
                    json.dump(row,f,separators=(",",":"))
                print(label,k,len(out),len(differences(requests,out)),"differences vs 061",flush=True)
    result={}
    for k in kinds:
        cfg=json.loads((OUTPUT/f"{label}-{k}.json").read_text())
        assert cfg["exe"]==digest(path(engine,weights)) and cfg["single"]==single
        assert cfg["sha"]==digest(path(engine,weights).parents[1]/"src/guesser.bin")
        assert cfg["weights"]==weights and cfg["engine"]==engine
        result[k]=cfg["answers"]
    return result


def same_engine(truth,engine,key,special):
    result={}
    for k in KINDS:
        if k=="general" and engine=="asm":
            trial=special[key][k]
            runs=1
        else:
            rows,_=check(f"review-{engine}-{k}-{key}-0")
            trial=answers(r for t in rows for r in t["requests"])
            runs=5
            for i in range(1,runs):
                check(f"review-{engine}-{k}-{key}-{i}",rows)
        result[k]=dict(runs=runs,disagreements=differences(truth[k],trial))
    return result


def measure(read_only=False):
    assert frozen()=="I4"
    original()
    assert "DORY_SCORE_TRACE" not in os.environ
    if not read_only:
        OUTPUT.mkdir(exist_ok=True,parents=True)
    reference={k:answers(teacher(k)) for k in KINDS}
    native={name:fresh(name,"trace",KINDS,True,read_only) for name in ("D029","C055","C064")}
    extra={key:fresh(key,"asm",["general"],False,read_only) for key in ("R","D4","I4")}
    result=dict(positions_are_zero_based=True,tokens={k:sum(len(q["out"]) for q in r)
                for k,r in reference.items()},greedy={},within_engine={},hidden={})
    for name,rows in native.items():
        result["greedy"][name]=dict(binary=digest(path("trace",name)),versus_061={
            k:differences(reference[k],rows[k]) for k in KINDS})
    result["d029_vs_055"]={k:differences(native["C055"][k],native["D029"][k]) for k in KINDS}
    for key,base in (("asm",native["D029"]),("cuda064",native["C064"]),("cuda",reference)):
        result["within_engine"][key]={w:same_engine(base,key,w,extra) for w in ("R","D4","I4")}
    for mode in ("single","spec"):
        a=read(BASE/f"D029-{mode}.dat")
        b=read(BASE/f"C055-{mode}.dat")
        result["hidden"][mode]=dict(shape=list(a["hidden"].shape),same_bits=
                                     a["hidden"].tobytes()==b["hidden"].tobytes())
    print(json.dumps(result,indent=2))
    dest=HERE/"native-checks.json"
    if read_only or dest.exists():
        assert json.loads(dest.read_text())==result
    else:
        with dest.open("x") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    assert all(not changes for changes in result["d029_vs_055"].values())
    assert all(not r["disagreements"] for byengine in result["within_engine"].values()
               for bykey in byengine.values() for r in bykey.values())


if __name__=="__main__":
    measure()
