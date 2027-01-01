"""replay.py TRACE TASKS ENGINE... : times engines with the recorded requests of some tasks, in order. TASKS are numbers, such as 2,5,9.
ENGINE is NAME=path/to/dory.exe, llama.cpp (reads every prompt in full, as our engine does) or llama.cpp+cache (its default).
Every engine writes as many words as the recorded reply has."""
import json, os, pathlib, statistics, sys, time, urllib.request
import fetch, play
R = fetch.root(); sys.path.insert(0, str(R / "windows/bench")); import run as judge      # for the baseline's command, never changed here

class Llama:
    def __init__(self, cache):
        flags = judge.CFG["baseline"]["flags"]; flags[flags.index("--ctx-size") + 1] = str(play.CTX)       # only in this process
        self.cache, self.e = cache, judge.LlamaCpp()
    def ask(self, prompt, n, **_):
        body = dict(prompt=prompt, n_predict=n, temperature=0, ignore_eos=True, cache_prompt=self.cache, stream=True, return_tokens=True)
        q = urllib.request.Request(self.e.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}); out, at, t0 = [], [], time.perf_counter()
        with urllib.request.urlopen(q) as r:
            for l in r:
                if l.startswith(b"data: "):
                    m = json.loads(l[6:])
                    if m.get("stop"): break
                    new = m.get("tokens", []); out += new; at += [time.perf_counter() - t0] * len(new)
        return out, at
    def close(self): self.e.close()

def main(trace, count, names):
    tasks = json.loads((R / f"build/agentic/{trace}.json").read_text())["tasks"]; tasks = [tasks[int(i)] for i in count.split(",")]
    todo = [s for t in tasks for s in t["steps"] if len(s["out"]) > 1]; words = sum(len(s["out"]) for s in todo); result = {}
    print(f"{len(tasks)} tasks, {len(todo)} requests, prompts of {statistics.mean(len(s['prompt']) for s in todo):.0f} tokens on average, {words} words to write")
    for name in names:
        name, _, exe = name.partition("="); judge.cool_down()
        e = play.Engine(R / exe) if exe else Llama(name.endswith("+cache"))
        try:
            p = e.p if exe else e.e.p; warm = judge.prompts()["warmup"]; rows = []
            e.ask(op="generate", prompt=warm, n=8); judge.trim(p.pid); e.ask(op="generate", prompt=warm, n=8)
            for s in todo:
                out, at = e.ask(op="generate", prompt=s["prompt"], n=len(s["out"]))
                if len(out) != len(s["out"]): raise RuntimeError(f"{name}: {len(out)} words instead of {len(s['out'])}")
                # llama.cpp may not write the end mark here, or it would stop. So the last token doesn't count
                same = next((i for i, (x, y) in enumerate(zip(out[:-1], s["out"])) if x != y), len(out) - 1)
                rows.append((at[0], at[-1], same == len(out) - 1, same))
            memory = judge.memory(p.pid) / 1e9
        finally: e.close()
        read, all_ = sum(r[0] for r in rows), sum(r[1] for r in rows)
        result[name] = dict(writing=(words - len(todo)) / (all_ - read), reading=sum(len(s["prompt"]) for s in todo) / read, first_word=read / len(todo), request=all_ / len(todo),
                            overall=words / all_, seconds=all_, same=sum(r[2] for r in rows), memory=memory, requests=len(todo), agree=[r[3] for r in rows], rows=[[round(x, 5) for x in r[:2]] for r in rows])
        r = result[name]
        print(f"{name:18} writing {r['writing']:6.1f} tok/s | first word after {r['first_word']:5.2f} s | a request takes {r['request']:5.2f} s, in all {all_:6.1f} s | words per second with the reading {r['overall']:6.1f} | same replies {r['same']}/{len(todo)} | {r['memory']:.2f} GB", flush=True)
        f = R / f"build/agentic/{trace}-times.json"; old = json.loads(f.read_text()) if f.exists() else {}; f.write_text(json.dumps({**old, name: dict(r, tasks=count)}))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3:])
