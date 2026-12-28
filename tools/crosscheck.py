# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""M0 step 3: llama.cpp generates greedily, then tools/reference.py re-scores what it wrote.

  uv run tools/crosscheck.py && uv run tools/reference.py check build/crosscheck.json
"""
import json, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import run

server, runs = run.LlamaCpp(), []
try:
    for p in run.prompts()["speed"]:
        prompt = p["ids"][-300:]  # the end of the long prompt is enough here
        body = dict(prompt=prompt, n_predict=48, temperature=0, ignore_eos=True, cache_prompt=False,
                    return_tokens=True, n_probs=20)
        req = urllib.request.Request(server.url + "/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req).read())
        top = [[[t["id"], t["logprob"]] for t in step["top_logprobs"]] for step in r["completion_probabilities"]]
        runs.append(dict(name=p["name"], prompt=prompt, tokens=r["tokens"], top=top))
        print(p["name"], repr(r["content"][:110]), f"{r['timings']['predicted_per_second']:.1f} tok/s")
finally:
    server.close()
(ROOT / "build").mkdir(exist_ok=True)
(ROOT / "build/crosscheck.json").write_text(json.dumps(runs))
