"""Investigate the first failed ordinary comparison, without timing or tuning."""
from common import HERE, ROOT, LAB, digest
import json
from validation import check
from play import DATA, Engine, load, compare_task
from stage import path

REF="review-general-greedy"
FAILED="review-asm-general-R-0"
INDEX=39
AT=156


def original():
    ref,_=check(REF)
    partial=list(load(FAILED))
    assert len(partial)==INDEX
    for a,b in zip(ref[:INDEX],partial,strict=True):
        compare_task(a,b)
    req=ref[INDEX]["requests"][0]
    assert len(req["out"])==160 and req["out"][AT]==27597
    return req


def compare(arms):
    r=original()
    details=[]
    for engine,name,single in arms:
        with Engine(engine,name,single=single) as e:
            tests=[]
            for i in range(2):
                s=e.ask(r["prompt"],r["n"])
                different=[n for n,(x,y) in enumerate(zip(s["out"],r["out"])) if x!=y]
                outcome=dict(length=len(s["out"]),stop=s["ended"],positions=different,
                             token=s["out"][AT],same=s["out"]==r["out"] and s["ended"]==r["ended"])
                if engine=="trace":
                    outcome["pass_widths"]=[[p["pass"],1+len(p["pick"]),p["accepted"],p["replay"]]
                                  for p in s["passes"] if AT-8<=p["pass"]<=AT+1]
                tests.append(outcome)
            details.append(dict(engine=engine,weights=name,single=single,exe=digest(path(engine,name)),
                                trials=tests))
            print(engine,name,single,tests[0],tests[0]==tests[1],flush=True)
    return details


if __name__=="__main__":
    dest=HERE/"ordinary-divergence.json"
    assert not dest.exists()
    arms=[("asm",k,False) for k in ("R","S","D4","I4")]
    arms+= [("cuda","R",False),("cuda064","I4",False),("trace","R",True),("trace","R",False)]
    data=dict(source=REF,failed=FAILED,completed=INDEX,partial_sha=digest(DATA/(FAILED+".jsonl")),
              index=INDEX,offset=AT,reference=27597,observed=11092,replays=compare(arms))
    with dest.open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
