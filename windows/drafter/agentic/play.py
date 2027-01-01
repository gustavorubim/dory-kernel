"""Run new tool tasks, record frozen teacher tokens and compare clean or instrumented engines."""
import argparse
import json
import os
import subprocess as sp
import sys
import threading
import time
from pathlib import Path

from lab import LAB, BUILD, ROOT, HERE, digest, remaining, preflight
from scenarios import chat, World, parse, ordinary, CTX, STOP
from stage import check_asm, MODEL, path

DATA = LAB / "episodes"
HERE_ARGS = {"ensure_ascii": False, "separators": (",", ":")}


def qualify(engine, weights):
    exe = path(engine, weights)
    identity = json.loads((exe.parents[1] / "identity.json").read_text())
    assert digest(exe) == identity["exe"] and digest(exe.parents[1] / "src/guesser.bin") == identity["net"]
    if engine == "asm":
        assert digest(check_asm()) == identity["exe"]
    return exe


def cool(seconds=70):
    until = time.monotonic() + seconds
    while True:
        try:
            preflight(90)
            return
        except RuntimeError:
            if time.monotonic() >= until or remaining() < 100:
                raise
            time.sleep(6)


def gpu():
    return sp.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.free",
                            "--format=csv,noheader,nounits"], text=True).strip()


class Engine:
    def __init__(self, engine, weights, capture=None, single=False, options=()):
        exe = qualify(engine, weights)
        env = os.environ.copy()
        for key in ("DORY_STUDY_STATES", "DORY_STUDY_SCALE", "DORY_STUDY_SINGLE", "DORY_PROFILE"):
            env.pop(key, None)
        self.trace = engine == "trace"
        assert self.trace or not (single or capture)
        if capture:
            assert not capture.exists()
            env["DORY_STUDY_STATES"] = str(capture)
            env["DORY_STUDY_SCALE"] = str(BUILD / "batch/data.scale")
        if single:
            env["DORY_STUDY_SINGLE"] = "1"
        cool()
        self.p = sp.Popen([str(exe), "--model", str(MODEL), "--loops", "2", "--ctx", str(CTX), "--chat", "1", *options],
                          cwd=ROOT, env=env, stdin=sp.PIPE, stdout=sp.PIPE, text=True, bufsize=1)
        self.timeout = threading.Timer(remaining(), self.p.kill)
        self.timeout.daemon = True
        self.timeout.start()
        try:
            assert self.read()["chat_v1"]
            print(engine, weights, "ready", gpu(), flush=True)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except (BrokenPipeError, sp.TimeoutExpired):
            self.p.kill()
            self.p.wait()
        finally:
            self.timeout.cancel()
            self.p.stdout.close()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited with {self.p.poll()}")
        return json.loads(line)

    def ask(self, prompt, n, stop=STOP):
        if remaining() < 15:
            raise TimeoutError("stopping before allocation ends")
        assert len(prompt) + n <= CTX and 0 < n
        line = json.dumps(dict(op="chat_generate", prompt=prompt, n=n, stop_ids=stop), **HERE_ARGS)
        out, passes, ttft, pre, extra = [], [], None, None, {}
        t0 = time.perf_counter()
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        while True:
            m = self.read()
            if "token" in m:
                if not out:
                    ttft = time.perf_counter() - t0
                out.append(m["token"])
            elif "done" in m:
                break
            elif "pass" in m:
                passes.append(m)
            elif "prefill" in m:
                assert m["prompt_tokens"] == len(prompt)
                pre = m["seconds"]
                extra = {k: m[k] for k in ("reused", "cache_bytes") if k in m}
            else:
                raise ValueError(m)
        seconds = time.perf_counter() - t0
        assert pre is not None and pre < seconds and 1 <= len(out) <= n
        ended = out[-1] in stop
        assert (ended or len(out) == n) and not any(v in stop for v in out[:-1])
        if self.trace:
            verify_passes(out, passes)
        return dict(out=out, ended=ended, seconds=seconds, ttft=ttft, prefill=pre, passes=passes, **extra)


def verify_passes(out, passes):
    i, accepted = 1, 0
    for j, event in enumerate(passes):
        assert event["pass"] == i and event["replay"] == accepted
        width = len(event["pick"])
        assert 0 <= width <= 7 and (event["source"] == 0) == (width == 0)
        accepted = 0
        for proposed in event["pick"]:
            if i + accepted == len(out) or proposed != out[i + accepted]:
                break
            accepted += 1
        delivered = min(1 + accepted, len(out) - i)
        event.update(accepted=accepted, delivered=delivered)
        assert 1 <= delivered <= width + 1
        i += delivered
        assert j == len(passes) - 1 or delivered == 1 + accepted
    assert i == len(out) and sum(e["delivered"] for e in passes) == len(out) - 1


def interact(world, engine, words, limit):
    messages, chunks = [], []
    clipped = False
    t0 = time.perf_counter()
    for turn, query in enumerate(world.questions):
        messages.append(dict(role="user", content=query))
        for step in range(4):
            prompt = words.ids(chat.render(messages, world.tools))
            room = CTX - len(prompt)
            if room < 96:
                clipped = True
                break
            n = min(limit, room)
            rec = engine.ask(prompt, n)
            ids = rec["out"][:-1] if rec["ended"] else rec["out"]
            reply = words.text(ids)
            think, _, said = reply.partition("</think>")
            calls = parse(said) if rec["ended"] else []
            messages.append(dict(role="assistant", reasoning_content=think, content=said.split("<tool_call>")[0].strip(),
                                 tool_calls=[dict(function=c) for c in calls]))
            results = []
            for call in calls:
                results.append(world.call(call))
                messages.append(dict(role="tool", content=results[-1]))
            chunks.append(dict(prompt=prompt, n=n, turn=turn, step=step, calls=calls, results=results, **rec))
            if not rec["ended"]:
                clipped = True
                break
            if not calls:
                break
        else:
            clipped = True
        if clipped:
            break
    return dict(id=world.id, family=world.family, queries=world.questions, clipped=clipped, requests=chunks,
                elapsed=time.perf_counter() - t0, state=world.summary())


def fresh(split, kind, start, count, engine, words, limit):
    for i in range(start, start + count):
        if kind in ("general", "direct"):
            prompt = ordinary(words, split, i, direct=kind == "direct")
            res = engine.ask(prompt, limit)
            yield dict(id=f"{split}-{kind}-{i}", family=("chat", "code", "math", "document")[i // 12],
                       requests=[dict(prompt=prompt, n=limit, turn=0, step=0, **res)])
        elif kind == "transfer":
            from transfer import Transfer
            yield interact(Transfer(i), engine, words, limit)
        elif kind == "edge":
            # Independent lengths that straddle chunk, recall and end-of-context boundaries.
            length = [1, 7, 8, 9, 249, 256, 257, 507, 508, 514, 1029, 2043, 3065, 3841, 4079, 4088, 4095][i]
            boilerplate = words.ids("The survey team marked the trail and noted each turn on the map. ")
            prompt = (boilerplate * (length // len(boilerplate) + 1))[:length]
            n = min(28, CTX - length)
            yield dict(id=f"edge-{i}", family="edge",
                       requests=[dict(prompt=prompt, n=n, turn=0, step=0, **engine.ask(prompt, n))])
        else:
            yield interact(World(split, i), engine, words, limit)


def load(name):
    with (DATA / f"{name}.jsonl").open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def replay(source, engine, start, count):
    for i, task in enumerate(load(source)):
        if i < start:
            continue
        if count and i >= start + count:
            break
        for j, req in enumerate(task["requests"]):
            result = engine.ask(req["prompt"], req["n"])
            compare(req, result, task["id"], j)
            req.update(result)
        task.pop("elapsed", None)
        yield task


def compare(a, b, name, j):
    if a["out"] != b["out"] or a["ended"] != b["ended"]:
        index = next((i for i, (x, y) in enumerate(zip(a["out"], b["out"])) if x != y),
                     min(len(a["out"]), len(b["out"])))
        raise ValueError(f"output mismatch {name} request {j} at {index}: "
                         f"{a['out'][index:index+6]} vs {b['out'][index:index+6]}")


def compare_task(a, b):
    for field in ("id", "state", "clipped"):
        assert a.get(field) == b.get(field), (field, a["id"])
    assert len(a["requests"]) == len(b["requests"])
    for j, (old, new) in enumerate(zip(a["requests"], b["requests"])):
        compare(old, new, a["id"], j)
        for field in ("calls", "results", "prompt"):
            assert old.get(field) == new.get(field), (field, a["id"], j)


def run(name, engine="trace", weights="R", split="train", kind="agent", start=0, count=0,
        source=None, capture=False, single=False, limit=448, reference=None, warm=False):
    DATA.mkdir(parents=True, exist_ok=True)
    filename = DATA / f"{name}.jsonl"
    assert not filename.exists()
    chunk = DATA / f"{name}.features" if capture else None
    assert not chunk or split == "train" and not source and kind == "agent"
    assert not (source and reference)
    assert source or count > 0
    args = {k: v for k, v in locals().items() if k not in ("filename", "chunk")}
    (DATA / f"{name}.config.json").write_text(json.dumps(args, indent=2))
    baseline = list(load(reference)) if reference else None
    words = chat.Words()
    total, decoding, elapsed, generated, requests, passes, clipped = 0, 0, 0, 0, 0, 0, 0
    t0 = time.monotonic()
    with Engine(engine, weights, chunk, single) as e, filename.open("x", encoding="utf8") as f:
        if warm:
            assert not capture
            for _ in range(2):
                e.ask(words.ids("Every week the team met for a short discussion. " * 86), 48)
        records = replay(source, e, start, count) if source else fresh(split, kind, start, count, e, words, limit)
        for task in records:
            if baseline is not None:
                compare_task(baseline[total], task)
            total += 1
            clipped += int(task.get("clipped", False))
            for r in task["requests"]:
                elapsed += r["seconds"]
                decoding += r["seconds"] - r["prefill"]
                generated += len(r["out"]) - 1
                requests += 1
                passes += len(r["passes"])
            f.write(json.dumps(task, **HERE_ARGS) + "\n")
            f.flush()
            if total in (1, 4) or total % 20 == 0:
                print(f"{name} {total} tasks {requests} requests {generated} decode tokens {clipped} clipped, "
                      f"{time.monotonic()-t0:.1f}s", flush=True)
        if baseline is not None:
            assert len(baseline) == total
        print("ending GPU", gpu(), flush=True)
    result = dict(name=name, tasks=total, requests=requests, clipped=clipped, decoded=generated,
                  decode_s=decoding, seconds=elapsed, rate=generated / decoding, passes=passes,
                  tpp=generated / passes if passes else None, hash=digest(filename))
    (DATA / f"{name}.summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--engine", choices=["trace", "cuda", "asm"], default="trace")
    p.add_argument("--weights", default="R")
    p.add_argument("--split", choices=["train", "dev", "confirm"], default="train")
    p.add_argument("--kind", choices=["agent", "general", "direct", "edge", "transfer"], default="agent")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--limit", type=int, default=448)
    p.add_argument("--source")
    p.add_argument("--reference")
    for opt in ("capture", "single", "warm"):
        p.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
