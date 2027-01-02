"""Validate published D4 numbers. Optionally re-check every local token without launching inference."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

WINDOWS = Path(__file__).resolve().parents[1]
AGENT = WINDOWS / "drafter/agentic"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(local):
    if local:
        sys.path.insert(0, str(AGENT))
        from validation import check as verify
        from play import DATA
        from checkpoint import exporter
        from lab import LAB
        assert callable(exporter())
    passes = read(AGENT / "measurements.json")
    for label, n in (("dev-R",12919), ("dev-D4",9956)):
        summary = passes[label]
        assert summary["passes"] == n and summary["decoded"] == 32950
        assert math.isclose(summary["tpp"], 32950/n)
    pairs = AGENT / "pairs"
    for tag in ("control1","repeat1"):
        r = read(pairs / (tag+".json"))
        assert len(r["observations"]) == 10 and r["matched_tokens"] == 384
        assert r["stable_control"] and r["control_range_over_median"] <= .05
        if tag == "control1":
            assert r["identical"] and r["largest_identical_score_change"] <= .05
    count = tokens = 0
    for label in ("confirm-cuda", "confirm-asm", "ordinary-general", "ordinary-direct"):
        record = read(pairs / (label+".json"))
        a,b = record["runs"]
        assert len(a) == len(b) == 5
        assert record["median_tps"] == [statistics.median(x) for x in (a,b)]
        gain = statistics.median(y/x-1 for x,y in zip(a,b,strict=True))
        assert math.isclose(gain,record["median_speedup"])
        assert record["tasks"] == (40 if label.startswith("confirm") else 48)
        if local:
            base = "confirm-greedy" if label.startswith("confirm") else label+"-R"
            ref,config = verify(base)
            if label.startswith("confirm"):
                assert config["single"]
            for weights,names,rates in zip(("R","D4"),record["arms"],record["runs"],strict=True):
                for name,rate in zip(names,rates,strict=True):
                    tasks,cfg = verify(name,ref)
                    assert cfg["weights"] == weights and rate == read(DATA / (name+".summary.json"))["rate"]
                    assert len(tasks) == record["tasks"]
                    count += 1
                    tokens += sum(len(r["out"]) for task in tasks for r in task["requests"])
        print(label, record["median_tps"], round(gain*100,3))
    cache = read(WINDOWS / "agentic-prefix/bundled-checks.json")
    for engine,weights in (("cuda","M"),("asm","S")):
        edge = cache[engine]
        assert edge["target"] == engine and edge["weights"] == weights
        assert (edge["requests"],edge["tokens"],edge["reused"],edge["mismatches"]) == (56,664,48896,0)
        if local:
            assert edge == read(LAB / f"cache/merged-edges-{engine}.json")
    if local:
        assert count == 40 and tokens == (32470*2 + 7680 + 6454)*10
        print(count,"runs checked,",tokens,"output IDs including repeated prompts and controls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    check(parser.parse_args().local)
