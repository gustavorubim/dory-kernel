"""Replace about half the agent targets, budgeting at whole-task boundaries."""
import argparse
import json
import shutil
from common import HERE, LAB, NIGHT, digest
from blend import fit, validate
from workflows import inspect, batch
import shard

OUTPUT = NIGHT / "varied"
BUDGET = 529537


def combine():
    assert shutil.disk_usage(NIGHT).free>20*2**30
    items = {str(i):inspect(str(i)) for i in range(6)}
    new = [batch(i)[0] for i in items]
    old = json.loads((LAB/"turns.json").read_text())["sources"]
    assert not set(new)&set(old)
    raw = shard.rows
    seen = set()
    selected = [0,0]

    def subset(name):
        second = int(name in old)
        for item in raw(name):
            task,r,*_ = item
            if not r["ended"] or len(r["out"])<9:
                continue
            if task["id"] not in seen:
                if sum(selected)>=(BUDGET if second else BUDGET//2):
                    continue
                assert task["id"].startswith("train-multi-") == (not second)
                seen.add(task["id"])
            selected[second] += len(r["out"])-1
            yield item

    # Keep the original packing and alignment implementation for both streams.
    try:
        shard.rows = subset
        shard.write(new+old, "overnight/varied",audit=True)
    finally:
        shard.rows = raw
    data = json.loads(OUTPUT.with_suffix(".json").read_text())
    assert sum(selected) == data["targets"] and BUDGET <= sum(selected) < BUDGET+4096
    assert selected[0] and selected[1] and len(seen)==data["tasks"]
    data.update(by_source=items, new_targets=selected[0], existing_targets=selected[1])
    print(selected,data["tasks"],flush=True)
    with (HERE/"varied.json").open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")


def verified():
    validate()
    m=json.loads((HERE/"varied.json").read_text())
    assert m["targets"]==m["new_targets"]+m["existing_targets"]
    assert BUDGET<=m["targets"]<BUDGET+4096
    assert digest(OUTPUT.with_suffix(".tokens"))==m["tokens_sha"]
    assert digest(OUTPUT.with_suffix(".states4"))==m["states_sha"]
    ordinary=json.loads((HERE/"teacher.json").read_text())["first_targets"]
    return m["targets"]/(m["original"]+ordinary+m["targets"])


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["combine","smoke","fit"])
    p.add_argument("--seed",type=int,default=4)
    a=p.parse_args()
    if a.action=="combine":
        combine()
    else:
        fit("I",a.seed,a.action=="smoke",shard=OUTPUT,ratio=verified())
