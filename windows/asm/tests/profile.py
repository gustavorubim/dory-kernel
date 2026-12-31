"""Check that optional profiling reports groups and resets without changing stdout."""
import json
import os
from pathlib import Path
import subprocess
import sys
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, MODEL, ROOT, check, exclusive, judge

args = [BUILD / "dory.exe", "--model", MODEL]
prompt = json.loads((ROOT / "build/trace/names.json").read_text())["ids"]
raw = (json.dumps(dict(op="generate", prompt=prompt, n=12)) + "\n")*2
with exclusive(judge()):
    def run(profile):
        env = dict(os.environ)
        env.pop("DORY_PROFILE", None)
        if profile:
            env["DORY_PROFILE"] = "1"
        result = subprocess.run(args, input=raw, env=env, capture_output=True, text=True, timeout=90)
        check(result.returncode == 0, (result.returncode, result.stderr[:1000]))
        return result
    normal = run(False)
    sampled = run(True)
check(sampled.stdout == normal.stdout and not normal.stderr, "Profiling changed stdout")
rows = sampled.stderr.splitlines()
check(sum(bool(re.match(r"1 passes of \d+ kcycles for " + str(len(prompt)) + " tokens$", line))
          for line in rows) == 2, "No per-request prefill report")
for item in ("norm", "head", "gdp", "guess", "mxfp8", "nvfp4", "attention"):
    check(item in sampled.stderr, "Missing " + item)
print("PASS | DORY_PROFILE groups, token counts, reset and output invariance")
