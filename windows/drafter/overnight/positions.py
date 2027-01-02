"""Matched F4/J4 experiment with the original full-turn marker initialization."""
import argparse
import json
from common import HERE, NIGHT, LAB, RUNS, digest
from lab import train
from fit import ready, finish
from blend import validate, SHARD, BUILDER, evidence
from checkpoint import EXTENDED
from untied import expand, render

START = NIGHT/"independent-markers"


def initialize():
    dest = START.with_suffix(".net")
    net = EXTENDED.with_suffix(".net")
    if not dest.exists():
        expand(net, dest)
    # Both formats use the same arbitrary fixed odds for this structural comparison.
    odds = (RUNS/"D4").with_suffix(".odds")
    a,b = list(render(net,odds,False)), list(render(dest,odds,True))
    assert b[0]==a[0][:-4]+bytes((1,0,0,0))
    assert b[1:6]==a[1:6] and b[6:12]==6*a[6:7]
    assert b[12:68]==a[7:15]*7 and b[68:]==a[15:]
    print("Position-specific tool matrices initialized",digest(dest),flush=True)


def run(seed, smoke=False):
    initialize()
    ratio = validate()
    ready()
    name = ("test" if smoke else "")+"J"
    steps = 24 if smoke else 10000
    if not smoke:
        evidence("testJ"+str(seed),24)
    train(name,seed,[NIGHT/"new", SHARD],START,EXTENDED.with_suffix(".init"),
          variant=BUILDER,steps=steps,options=("--untied","1"))
    full = name+str(seed)
    row = evidence(full,steps)
    row.update(share_before_mask=ratio)
    print(row,flush=True)
    if smoke:
        a,b = [(RUNS/f"test{k}{seed}.log").read_text().splitlines() for k in ("F","J")]
        assert a[0]==b[0] and a[2]==b[2] and "words per pass" in b[2]
        assert row["mass"]==evidence("testF"+str(seed),24)["mass"]
    else:
        finish(full)
        with (HERE/f"mix-{full}.json").open("x") as f:
            json.dump(row,f,indent=2)
            f.write("\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["init","smoke","fit"])
    args=p.parse_args()
    if args.action=="init":
        initialize()
    else:
        run(4,args.action=="smoke")
