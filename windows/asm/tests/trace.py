"""Separate MASM host errors from GPU translation errors using the 055 test cubin."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, MODEL, ROOT, check, exclusive, judge

base = ROOT / "build/trace"
info = json.loads((base / "names.json").read_text())
ids = np.asarray(info["ids"], dtype="<i4")
name_exe = "device_trace.exe" if "--ptx" in sys.argv else "trace.exe"
with exclusive(judge()):
    data = subprocess.check_output([BUILD / name_exe, "--model", MODEL],
                                   input=ids.tobytes(), timeout=50)
pos = 0
errors = {}
for name in info["names"] + ["logits"]:
    ref = np.fromfile(base / (name + ".f32"), "<f4")
    got = np.frombuffer(data, "<f4", len(ref), offset=pos)
    pos += ref.nbytes
    error = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    errors[name] = float(error)
    if error > 0.01 or name in ("embed", "in0", "in13", "state0", "state1", "out51", "logits"):
        print(name, error, got[:2], ref[:2])
    check(np.isfinite(error) and error < 0.01, f"First divergent layer {name}")
check(pos == len(data), "Trace size mismatch")
print(f"PASS | {len(errors)} comparisons | max error {max(errors.values()):.6g} | {name_exe}")
