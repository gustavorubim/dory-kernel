"""A development-only DORY_PROFILE capture, deliberately outside the judge."""
import json
import os
from pathlib import Path
import subprocess
import sys
from lab import BUILD, MODEL, ROOT, check, exclusive, judge

prompt = json.loads((ROOT / "build/fresh.json").read_text())
length = int(sys.argv[1]) if len(sys.argv)>1 else 256
ids = (sum(prompt, [])*8)[:length]
request = dict(op="generate", prompt=ids, n=min(64, 4096-len(ids)))
with exclusive(judge()):
    r = subprocess.run([BUILD / "dory.exe", "--model", MODEL], text=True,
                       input=json.dumps(request)+"\n", capture_output=True,
                       env=dict(os.environ, DORY_PROFILE="1"), timeout=180)
check(not r.returncode, r.stderr[-500:])
check(len(r.stdout.splitlines()) == request["n"]+2, "Missing tokens")
(BUILD / f"profile-{length}.log").write_text(r.stderr)
for line in r.stderr.splitlines():
    if " passes of " in line:
        print(line)
    elif float(line.split("%")[0]) >= 3:
        print("  " + line)
