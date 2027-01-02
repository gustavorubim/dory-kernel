"""One copy of D4's multi-turn shard after ten ordinary data sources."""
import argparse
import json
import re
from common import HERE, LAB, NIGHT, RUNS, digest
from lab import trainer, train, SOURCES
from checkpoint import EXTENDED
from fit import ready, curve, finish
from mix import sliding
from stage import replace
from untied import match_shuffle

BUILDER = "mixed-schedule"
SHARD = LAB / "turns"


def mixed(src):
    assert len(SOURCES) == 9
    return replace(sliding(match_shuffle(src)), "if (set >= 9 && mark != '!'",
                   "if (set >= 10 && mark != '!'")


def validate():
    meta = json.loads((LAB/"turns.json").read_text())
    data = json.loads((HERE/"teacher.json").read_text())
    assert meta["targets"] == 529537 and meta["turns"] == 3307
    assert digest(SHARD.with_suffix(".tokens")) == meta["tokens_sha"]
    assert SHARD.with_suffix(".states4").stat().st_size == meta["rows"]*4608
    assert digest(SHARD.with_suffix(".states4")) == meta["states_sha"]
    assert digest(NIGHT/"new.states4") == data["states_sha256"]
    previous = json.loads((RUNS/"D4.config.json").read_text())["sha256"]
    for ext in (".init", ".net"):
        path = EXTENDED.with_suffix(ext)
        assert digest(path) == previous[str(path)]
    return meta["targets"]/(meta["original"]+meta["targets"]+data["first_targets"])


def evidence(name, steps):
    curve(name, steps)
    src = (RUNS/(name+".log")).read_text()
    assert "18076 words" in src
    counts = re.findall(r"agent positions (\d+) / (\d+), multi-target (\d+) / (\d+), normalized weight ([\d.]+)",src)
    (pos,total,multi,n,mass), = counts
    assert 0 < int(pos) <= int(multi) and int(pos) < int(total)
    assert 0 < float(mass) < 1
    return dict(first=int(pos), all_first=int(total), multi=int(multi), all_multi=int(n), mass=float(mass))


def fit(arm, seed, smoke=False, options=(), builder=BUILDER, shard=SHARD, ratio=None):
    if ratio is None:
        assert shard == SHARD
        ratio = validate()
    ready()
    prefix = ("test" if smoke else "") + arm
    name = prefix + str(seed)
    if not smoke:
        evidence("test"+arm+str(seed), 24)
    steps = 24 if smoke else 10000
    train(prefix, seed, [NIGHT/"new", shard], EXTENDED, EXTENDED.with_suffix(".init"),
          variant=builder, steps=steps, options=options)
    row = evidence(name, steps)
    row.update(share_before_mask=ratio)
    print(row, flush=True)
    if not smoke:
        finish(name)
        with (HERE/f"mix-{name}.json").open("x") as f:
            json.dump(row, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build","smoke","fit","audit"])
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()
    if args.action == "build":
        trainer(BUILDER, mixed)
    elif args.action == "audit":
        print(validate())
    else:
        fit("F", args.seed, args.action == "smoke")
