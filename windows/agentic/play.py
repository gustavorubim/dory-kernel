"""play.py NAME TASKS [--engine EXE] : the model works through BFCL's multi-turn tasks with simulated tools, one call at a time.
Writes every request (prompt and reply as tokens) to build/agentic/NAME.json, so that replay.py can time any engine with them."""
import argparse, json, subprocess, time
import chat, fetch, tools
CTX, MOST, STEPS = 8192, 2048, 20        # 8,192 tokens is our engine's limit; 20 calls per question is BFCL's
STOP = [2, 11]                            # the model's end-of-text tokens

class Engine:
    def __init__(self, exe, ctx=CTX):
        self.p = subprocess.Popen([str(exe), "--model", str(chat.MODEL), "--loops", "2", "--ctx", str(ctx), "--chat", "1"], cwd=fetch.root(),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.read()
    def read(self):
        l = self.p.stdout.readline()
        if not l: raise RuntimeError("the engine stopped")
        return json.loads(l)
    def ask(self, **r):
        self.p.stdin.write(json.dumps(r) + "\n"); self.p.stdin.flush(); out, at, t0 = [], [], time.perf_counter()
        while "done" not in (m := self.read()):
            if "token" in m: out.append(m["token"]); at.append(time.perf_counter() - t0)
        return out, at
    def close(self): self.p.kill(); self.p.wait()

def chosen(n):
    """Evenly spread over all tasks. The ones with the math tool need another package."""
    t = [t for t in tools.tasks() if "MathAPI" not in t["involved_classes"]]
    return [t[i * len(t) // n] for i in range(n)]

def play(task, e, words):
    described = tools.descriptions(task); world, right = tools.World(task), tools.World(task); messages, seen, steps, good = [], [], [], []
    full = False
    for turn, question in enumerate(task["question"]):
        messages += question
        for step in range(STEPS):
            prompt = words.ids(chat.render(messages, described)); room = CTX - len(prompt)
            if room < 256: full = True; break
            out, at = e.ask(op="chat_generate", prompt=prompt, n=min(MOST, room), stop_ids=STOP)
            text = words.text(out).replace("<|im_end|>", "").replace("</s>", ""); think, _, said = text.partition("</think>")
            calls = tools.parse(said, described)
            steps.append(dict(turn=turn, prompt=prompt, out=out, first=at[0], seconds=at[-1], at=[round(t, 5) for t in at], calls=len(calls), ended=out[-1] in STOP))
            messages.append(dict(role="assistant", reasoning_content=think, content=said.split("<tool_call>")[0].strip(), tool_calls=[dict(function=c) for c in calls]))
            if not calls: break
            for c in calls:
                seen.append(world.call(c["name"], kw=c["arguments"])); messages.append(dict(role="tool", content=seen[-1]))
        if full: good += [False] * (len(task["question"]) - turn); break
        wanted = [right.line(c) for c in task["answers"][turn]]       # BFCL's rule: the same state, and every expected result seen
        good.append(world.same(right) and tools.contains(seen, wanted))
    return dict(id=task["id"], tools=task["involved_classes"], good=good, full=full, steps=steps, messages=messages)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("name"); a.add_argument("tasks", type=int); a.add_argument("--engine", default="build/climb-058/c063/windows/build/dory.exe"); a = a.parse_args()
    words, e, out, t0 = chat.Words(), Engine(fetch.root() / a.engine), [], time.time()
    for t in chosen(a.tasks):
        out.append(r := play(t, e, words)); s = r["steps"]
        print(f"{r['id']:22} {sum(r['good'])}/{len(r['good'])} questions right, {len(s):3} requests, prompts up to {max(len(x['prompt']) for x in s)}, {sum(len(x['out']) for x in s):5} words written, "
              f"{sum(x['seconds'] for x in s):5.1f} s{', context full' if r['full'] else ''}{'' if all(x['ended'] for x in s) else ', a reply was cut off'}  [{time.time() - t0:.0f} s]", flush=True)
        (fetch.root() / f"build/agentic/{a.name}.json").write_text(json.dumps(dict(engine=a.engine, tasks=out)))
    e.close(); s = [x for r in out for x in r["steps"]]; n = sum(len(x["out"]) - 1 for x in s)
    print(f"{sum(all(r['good']) for r in out)} of {len(out)} tasks fully right, {sum(sum(r['good']) for r in out)} of {sum(len(r['good']) for r in out)} questions | {len(s)} requests | "
          f"writing {n / sum(x['seconds'] - x['first'] for x in s):.1f} tok/s | reading {sum(len(x['prompt']) for x in s) / sum(x['first'] for x in s):.0f} tok/s")
