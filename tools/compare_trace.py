# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Finds the first layer where the engine leaves the reference.

  uv run tools/reference.py trace             writes build/trace/
  uv run tools/compare_trace.py [ENGINE]      runs the engine on the same prompt and compares (default mac/build/dory)
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ref, got = ROOT / "build/trace", ROOT / "build/trace_engine"
got.mkdir(parents=True, exist_ok=True)
info = json.loads((ref / "names.json").read_text())
engine = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "mac/build/dory")
p = subprocess.Popen([engine, "--model", str(ROOT / "models/Dory2.0-4B-NVFP4"), "--loops", "2", "--ctx", "4096"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
print("ready:", p.stdout.readline().strip())
p.stdin.write(json.dumps(dict(op="trace", prompt=info["ids"], dir=str(got))) + "\n")
p.stdin.flush()
print("trace:", p.stdout.readline().strip())
p.kill()
bad = 0
for n in info["names"] + ["logits"]:
    a, b = np.fromfile(ref / f"{n}.f32", "<f4"), np.fromfile(got / f"{n}.f32", "<f4")
    err = np.linalg.norm(a - b) / np.linalg.norm(a) if a.shape == b.shape else np.inf
    if not err < 0.01:
        bad += 1
    if not err < 0.01 and bad <= 5 or n in ("embed", "in0", "in13", "state0", "state1", "out51", "logits"):
        print(f"{n:12s} relative error {err:.2e}{'   <-- off' if not err < 0.01 else ''}")
print("all layers match" if not bad else f"{bad} of {len(info['names']) + 1} differ")
