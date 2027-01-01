"""Frozen D4 diagnostic on the archived 063 assembly port. No ledger writes or model selection."""
import argparse
import json
import shutil
import statistics
import sys
import threading
from lab import BUILD, HERE, LAB, ROOT, RUNS, digest, remaining, preflight
from stage import WEIGHTS
from trial import D4

sys.path.insert(0, str(ROOT / "windows/bench"))
import run as bench

ARCHIVE = BUILD / "climb-058/asm_063/windows"
EXE = "4162e975e6d49ae8970ea786f93f360efff562a890662bf3a8d86e018743cb1f"
WORK = LAB / "archive-063"
TRIALS = WORK / "observations.jsonl"
DEST = HERE / "pairs/port-063.json"


def prepare():
    assert bench.ROOT == ROOT and bench.CFG["ctx"] == 4096 and bench.CFG["loops"] == 2
    assert bench.CFG["generate_tokens"] == 96 and len(bench.prompts()["speed"]) == 4
    for tag,net,sha in (("R",ARCHIVE / "src/guesser.bin",WEIGHTS["R"][1]),
                        ("D4",RUNS / "D4.bin",D4)):
        dest = WORK / tag / "windows"
        for src, rel, expected in [(ARCHIVE / "build/dory.exe","build/dory.exe",EXE),
                                   (net,"src/guesser.bin",sha)]:
            assert digest(src) == expected
            target = dest / rel
            if not target.exists():
                target.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src,target)
            assert digest(target) == expected
    print("Archived port and both study copies verified",flush=True)


class Observed(bench.Engine):
    """Return the original timings. Keep the emitted tokens only for equality checks."""
    def __init__(self,tree,outputs):
        self.outputs = outputs
        self.guard = None
        try:
            super().__init__(tree)
        except BaseException:
            if hasattr(self,"p"):
                self.close()
            raise

    def read(self):
        if self.guard is None:
            self.guard=threading.Timer(max(0,remaining()),self.p.kill)
            self.guard.daemon=True
            self.guard.start()
        return super().read()

    def generate(self,prompt,n):
        result = super().generate(prompt,n)
        if n == bench.CFG["generate_tokens"]:
            self.outputs.append(result[0])
        return result

    def close(self):
        if self.guard is not None:
            self.guard.cancel()
        super().close()
        self.log.close()


def diagnostic():
    if TRIALS.exists() or DEST.exists():
        raise FileExistsError("Existing diagnostic is immutable")
    if remaining() < 40:
        raise TimeoutError("Insufficient time for a matched diagnostic")
    bench.cool_down()
    preflight(35)
    bench.preflight()
    reference, records = None, []
    for pair in range(1,6):
        order = ("R","D4") if pair % 2 else ("D4","R")
        if remaining() < 36:
            break
        for tag in order:
            if remaining() < 18:
                break
            bench.cool_down()
            preflight(15)
            tokens = []
            result = bench.speed_run(lambda tree: Observed(tree,tokens),WORK/tag,"speed")
            assert len(tokens) == 4 and all(len(ids)==96 for ids in tokens)
            if reference is None:
                reference=tokens
            if tokens != reference:
                raise ValueError("Different output on archived port")
            row = dict(pair=pair, weights=tag, **result)
            records.append(row)
            with TRIALS.open("a") as f:
                f.write(json.dumps(row)+"\n")
            print(row,"seconds left",remaining(),flush=True)
    paired = [records[i:i+2] for i in range(0,len(records)-1,2)]
    if not paired:
        raise RuntimeError("No complete comparison")
    gains = []
    for group in paired:
        speeds = {r["weights"]:r["decode"] for r in group}
        gains.append(speeds["D4"]/speeds["R"]-1)
    medians = {arm:statistics.median(r["decode"] for g in paired for r in g if r["weights"]==arm)
               for arm in ("R","D4")}
    output = dict(exe=EXE, networks=dict(R=WEIGHTS["R"][1],D4=D4), workload="speed",
                  outputs=384, decoded=380, token_mismatches=0, observations=records, complete_pairs=len(gains),
                  decode_gains=gains, median_decode=medians, median_pair_gain=statistics.median(gains))
    with DEST.open("x") as f:
        json.dump(output,f,indent=2)
        f.write("\n")
    print(medians,gains,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--measure",action="store_true")
    args=parser.parse_args()
    prepare()
    if args.measure:
        diagnostic()
