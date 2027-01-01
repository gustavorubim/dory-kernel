"""lengths.py ENGINE... : milliseconds until the first word, by prompt length, for engines named as in replay.py. Median of three."""
import json, statistics, sys
import fetch, play, replay
N = [32, 64, 128, 256, 512, 1024, 2048, 4096, 7168]; t = json.loads((fetch.root() / "build/agentic/twelve.json").read_text())["tasks"]; text = [x for s in t[0]["steps"] for x in s["prompt"][4500:]] * 2
print(" " * 12 + "".join(f"{n:>9}" for n in N) + "   tokens in the prompt")
for name in sys.argv[1:]:
    name, _, exe = name.partition("="); e = play.Engine(fetch.root() / exe) if exe else replay.Llama(False)
    try:
        e.ask(op="generate", prompt=text[:900], n=4); ms = [statistics.median(e.ask(op="generate", prompt=text[k * 50 + n % 97:][:n], n=2)[1][0] for k in range(3)) for n in N]
    finally: e.close()
    print(f"{name:12}" + "".join(f"{1000 * m:9.0f}" for m in ms) + "   ms\n" + " " * 12 + "".join(f"{n / m:9.0f}" for n, m in zip(N, ms)) + "   tokens per second", flush=True)
