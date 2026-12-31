"""Development profile. The official judge never sets DORY_PROFILE."""
import json
import os
import subprocess
import sys
from evaluate import BUILD, HERE, MODEL, build_info, check, exclusive, judge, stage
from inputs import DATA
from test_formats import check_model

length = int(sys.argv[1]) if len(sys.argv) > 1 else 256
check_model(MODEL)
words = sum(json.loads(DATA.read_text()), [])*8
requests = [dict(op="generate", prompt=words[:length], n=min(128,4096-length))]
with exclusive(judge()), stage(HERE, build_info(HERE, False)) as tree:
    p = subprocess.run([tree / "windows/build/dory.exe", "--model", MODEL, "--loops", "2", "--ctx", "4096"],
                       text=True, input="".join(json.dumps(x)+"\n" for x in requests), capture_output=True,
                       env=dict(os.environ, DORY_PROFILE="1"), timeout=100)
check(p.returncode == 0, p.stderr[-400:])
(BUILD / f"profile-{length}.log").write_text(p.stderr)
for line in p.stderr.splitlines():
    if " passes of " in line:
        print(line)
    elif float(line.split("%")[0].strip()) >= 4:
        print(" ", line.strip()[:127])
