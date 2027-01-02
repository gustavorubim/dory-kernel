"""One untimed output audit, followed by the two declared five-pair blocks."""
import argparse
import json
import shutil
from common import HERE, NIGHT, digest
from current import WORK, BINARY, selected, validate
from panels import record
from play import Engine, cool
from port063 import Observed, bench
from speed import output_id, measure
from stage import path, check_asm

ASM=NIGHT/"d029speed"
FILE=HERE/"greedy-speed.json"


def prepare():
    assert selected("agent")=="I4"
    original=check_asm()
    native=json.loads((HERE/"native-checks.json").read_text())
    assert not any(native["d029_vs_055"].values())
    assert all(not result["disagreements"] for arm in native["within_engine"].values()
               for group in arm.values() for result in group.values())
    for k in ("R","I4"):
        validate(k,check_only=True)
        exe=path("asm",k)
        assert digest(original)==digest(exe)
        for src,dest,h in [(exe,"build/dory.exe",digest(original)),
                           (exe.parents[1]/"src/guesser.bin","src/guesser.bin",record(k))]:
            target=ASM/k/"windows"/dest
            assert digest(src)==h
            if not target.exists():
                target.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src,target)
            assert digest(target)==h
    return digest(original)


def audit(binary):
    assert not FILE.exists()
    prompts=[row["ids"] for row in bench.prompts()["speed"]]
    assert len(prompts)==4 and bench.CFG["generate_tokens"]==96
    hashes={}
    truth=None
    mismatch={}
    for name in ("C064","D029"):
        with Engine("trace",name,single=True) as e:
            out=[e.ask(p,96,stop=[])["out"] for p in prompts]
        if truth is None:
            truth=out
        hashes[name]=output_id(out)
        mismatch[name]=sum(x!=y for a,b in zip(out,truth,strict=True) for x,y in zip(a,b,strict=True))
    for label,tree in (("cuda064",WORK),("asm",ASM)):
        for key in ("R","I4"):
            cool()
            out=[]
            e=Observed(tree/key,out)
            try:
                for p in prompts:
                    e.generate(p,96)
            finally:
                e.close()
            assert len(out)==4 and all(len(a)==96 for a in out)
            hashes[label+"-"+key]=output_id(out)
            mismatch[label+"-"+key]=sum(x!=y for a,b in zip(out,truth,strict=True)
                                         for x,y in zip(a,b,strict=True))
    result=dict(outputs=384,asm=binary,cuda=BINARY,hashes=hashes,differences=mismatch)
    print(result,flush=True)
    with FILE.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    assert not any(mismatch.values()) and len(set(hashes.values()))==1


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("audit","cuda064","asm"))
    p.add_argument("--control",default="2")
    a=p.parse_args()
    assert a.control.isalnum()
    device=prepare()
    if a.action=="audit":
        audit(device)
    else:
        data=json.loads(FILE.read_text())
        truth=data["hashes"]["C064"]
        assert data["cuda"]==BINARY and data["asm"]==device
        assert not any(data["differences"].values()) and len(set(data["hashes"].values()))==1
        if a.action=="cuda064":
            measure("064reverse",a.control,"I4",record("I4"),WORK,BINARY,True,truth)
        else:
            measure("D029agent",a.control,"I4",record("I4"),ASM,device,False,truth)
