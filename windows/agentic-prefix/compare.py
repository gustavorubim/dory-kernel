"""Serial cold/warm comparisons. Requires the local win/drafter-agentic lab."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

from build import LAB, ROOT
sys.path.insert(0, str(ROOT / "worktrees/win-drafter-agentic/windows/drafter/agentic"))
from play import Engine, compare, compare_task, gpu, interact, load
from scenarios import chat, World

RESULTS = LAB / "cache"


def reset(engine):
    engine.p.stdin.write('{"op":"cache_reset"}\n')
    engine.p.stdin.flush()
    assert engine.read() == {"done": True}


def reuse(before, after):
    matched = next((i for i, (x, y) in enumerate(zip(before, after)) if x != y), min(len(before), len(after)))
    return max(0, min(len(before) - 9, len(after) - 9, matched - 1)) // 256 * 256


def edges():
    rng = random.Random(40102)
    a = rng.choices(range(1050, 23000), k=4096)
    b = rng.choices(range(1050, 23000), k=4096)
    for i in [1, 7, 8, 9, 255, 256, 257, 264, 265, 266, 512, 520, 521, 1033, 768, 4095, 4095, 4094, 4088, 3920, 3848, 3850]:
        yield "chat", a[:i]
    for i in [0, 255, 256, 257, 511, 512, 513, 768, 769, 1024, 1025, 2049, 3597]:
        yield "chat", a[:3628]
        yield "chat", a[:i] + b[i:3651]
    yield "chat", a[:1200]
    yield "generate", b[:1200]
    yield "chat", a[:1321]
    yield "chat", a[:1352]
    yield "reset", []
    yield "chat", a[:1600]
    yield "chat", a[:1621]
    yield "chat", b[:4087]
    yield "chat", a[:1400]


def exercise(e, cache):
    previous = []
    for op, prompt in edges():
        if op == "reset":
            if cache:
                reset(e)
            previous = []
        elif op == "generate":
            e.p.stdin.write(json.dumps(dict(op=op, prompt=prompt, n=4)) + "\n")
            e.p.stdin.flush()
            tokens = [e.read()["token"] for _ in range(4)]
            assert e.read()["done"]
            previous = []
            yield dict(out=tokens, ended=False)
        else:
            r = e.ask(prompt, min(14, 4096-len(prompt)))
            assert r.get("reused", 0) == (reuse(previous, prompt) if cache else 0)
            previous = prompt
            yield r


def variant(target):
    if target == "asm":
        from build import DEVICE, ASMCOPY, check_asm, sha
        check_asm()
        assert sha(ASMCOPY / "build/linked/dory.2.sm_89.cubin") == DEVICE
        return "prefixasm"
    return "prefix"


def test(weights, name, target):
    with Engine(target, weights) as e:
        expected = list(exercise(e, False))
    with Engine(variant(target), weights, options=["--prefix_cache", "1"]) as e:
        seen = list(exercise(e, True))
        info = gpu()
    assert len(seen) == len(expected)
    for i, (a, b) in enumerate(zip(expected, seen)):
        compare(a, b, "edge", i)
    result = dict(requests=len(seen), tokens=sum(len(x["out"]) for x in seen),
                  reused=sum(x.get("reused", 0) for x in seen), peak_bytes=max(x.get("cache_bytes", 0) for x in seen),
                  ending_gpu=info, weights=weights, target=target, mismatches=0)
    print(json.dumps(result), flush=True)
    with (RESULTS / f"{name}.json").open("x") as f:
        json.dump(result, f, indent=2)


def duel(name, source, weights, mode, limit, live, target):
    records = list(load(source))
    if limit:
        records = records[:limit]
    if live:
        from play import DATA
        cfg = json.loads((DATA / f"{source}.config.json").read_text())
        assert cfg["kind"] == "agent" and cfg["split"] in ("dev", "confirm") and not cfg["source"]
    is_cache = mode == "on"
    engine = target if mode == "control" else variant(target)
    words = chat.Words() if live else None
    with (RESULTS / f"{name}.jsonl").open("x") as f, Engine(
            engine, weights, options=["--prefix_cache", "1" if is_cache else "0"]) as e:
        warm = [1204, 1499, 2309, 2801, 10124, 4668] * 128
        for _ in range(2):
            e.ask(warm, 48)
        pre, total, nt, hits, generated, tasks, service = 0, 0, 0, 0, 0, 0, 0
        for i, task in enumerate(records):
            start = time.perf_counter()
            if is_cache:
                reset(e)
            if live:
                current = interact(World(cfg["split"], cfg["start"] + i), e, words, cfg["limit"])
                actual = current["requests"]
            else:
                actual = [e.ask(r["prompt"], r["n"]) for r in task["requests"]]
            wall = time.perf_counter() - start
            if live:
                compare_task(task, current)
            before, rows = [], []
            for j, (old, new) in enumerate(zip(task["requests"], actual, strict=True)):
                compare(old, new, task["id"], j)
                prompt = old["prompt"]
                reused = new.get("reused", 0)
                assert reused == (reuse(before, prompt) if is_cache else 0)
                before = prompt
                nt += len(prompt)
                hits += reused
                generated += len(new["out"]) - 1
                pre += new["prefill"]
                service += new["seconds"]
                rows.append(dict(prompt=len(prompt), tokens=len(new["out"]), reused=reused,
                                 bytes=new.get("cache_bytes", 0), seconds=new["seconds"], ttft=new["ttft"],
                                 prefill=new["prefill"]))
            total += wall
            tasks += 1
            f.write(json.dumps(dict(id=task["id"], elapsed=wall, requests=rows)) + "\n")
            f.flush()
            if (i+1) % 10 == 0:
                print(name, tasks, round(total, 2), "s", hits, "/", nt, flush=True)
        print("ending GPU", gpu())
    result = dict(mode=mode, weights=weights, tasks=tasks, source=source, live=live, target=target, total=total, prefill=pre,
                  prompt=nt, reused=hits, decoded=generated, decode_tps=generated/(service-pre), service=service)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("mode", choices=["test", "on", "off", "control"])
    p.add_argument("--weights", default="R")
    p.add_argument("--target", default="cuda", choices=["cuda","asm"])
    p.add_argument("--source", default="dev-R")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    RESULTS.mkdir(exist_ok=True, parents=True)
    if args.mode == "test":
        test(args.weights, args.name, args.target)
    else:
        duel(args.name, args.source, args.weights, args.mode, args.limit, args.live, args.target)
