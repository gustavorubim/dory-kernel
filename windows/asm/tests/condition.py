from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, MODEL, ROOT, check
sys.path.insert(0, str(ROOT / "tools"))
import reference

for loops in (1, 2, 3, 4):
    reference.K = loops
    expected = np.stack([reference.condition(i) for i in range(loops)])
    got = subprocess.check_output([BUILD / "condition.exe", "--model", MODEL, "--loops", str(loops)])
    got = np.frombuffer(got, "<f4").reshape(loops, 256)
    err = np.linalg.norm(got - expected) / np.linalg.norm(expected)
    check(err < 1.e-5, f"Condition K={loops} error {err}")
    print(f"PASS | K={loops} | conditioning relative L2 error {err:.3g}")
