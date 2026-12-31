"""Compare sequential, reset and seven_all generation with the frozen control."""
from pathlib import Path
import json
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, CONTROL, MODEL, ROOT, check, exclusive, judge, stage

items = json.loads((ROOT / "build/fresh.json").read_text())
stream = sum(items, []) * 8
check(len(stream) >= 4096, "Need a longer pool of local development prompts")
cases = [(p, 64) for p in items[:4]]
cases += [(stream[:n], 24) for n in (1, 4, 8, 9, 16, 17, 255, 256, 257, 508, 520, 521)]
cases += [(stream[:3968], 128), (stream[:4095], 1), (items[0], 64)]
if "--quick" in sys.argv:
    cases = cases[:2]
j = judge()
with exclusive(j):
    ctl = j.Engine(CONTROL)
    try:
        expected = [ctl.generate(p, n)[0] for p, n in cases]
    finally:
        ctl.close()
    if "--diagnostic" in sys.argv:
        name = "MASM + 055 diagnostic GPU"
        raw = b"".join(struct.pack(f"<{2+len(p)}I", len(p), n, *p) for p, n in cases)
        result = subprocess.check_output([BUILD / "generation.exe", "--model", MODEL],
                                         input=raw, timeout=100)
    else:
        name = "MASM + authored PTX"
        result = bytearray()
        with stage() as tree:
            engine = j.Engine(tree)
            try:
                for (p, n), want in zip(cases, expected):
                    tokens = engine.generate(p, n)[0]
                    check(len(tokens) == n, "Wrong token count")
                    result.extend(struct.pack(f"<{n}I", *tokens))
                    agreed = sum(x == y for x, y in zip(tokens, want))
                    print(f"{len(p)} + {n} | {agreed}/{n} agree", flush=True)
            finally:
                engine.close()
    pos = 0
    for (p, n), want in zip(cases, expected):
        got = struct.unpack_from(f"<{n}I", result, pos)
        pos += n*4
        if list(got) != want:
            i = next(k for k in range(n) if got[k] != want[k])
            raise AssertionError(f"{len(p)} + {n} at {i}, got {got[i]}, wanted {want[i]}")
    check(pos == len(result), "Output length")
    print(f"PASS | {len(cases)} requests | {pos//4} greedy tokens | {name}")
