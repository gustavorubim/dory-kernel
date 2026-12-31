"""Inspect the first 96 outputs of every dispatch in the first recurrent layer."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, MODEL, ROOT, exclusive, judge

ids = json.loads((ROOT / "build/trace/names.json").read_text())["ids"]
with exclusive(judge()):
    data = subprocess.check_output([BUILD / "steps.exe", "--model", MODEL],
                  input=np.array(ids[:int(sys.argv[1])], "<i4").tobytes(), timeout=60)
for p in range(0, len(data), 424):
    tag, fmt, _, rows, cols, ins, outs, scale, top = struct.unpack_from("<7IfI", data, p)
    v = np.frombuffer(data, "<f2" if tag == 1 else "<f4", offset=p+40, count=96)
    print(p//424, tag, fmt, rows, cols, scale, top, v[:4], np.abs(v).max(), np.isnan(v).sum())
