"""Cross every prefix length and width, then check the *next* predictions."""
from pathlib import Path
import json
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, CONTROL, MODEL, ROOT, check, exclusive, judge

stream = sum(json.loads((ROOT / "build/fresh.json").read_text()), [])
prompts = [stream[:13], stream[:253], stream[:517]]
cases = [(prompts[0], w, a) for w in range(1, 9) for a in range(w)]
cases += [(p, 8, a) for p in prompts[1:] for a in range(8)]
length = 12


def run(batch):
    raw = bytearray()
    for prompt, width, right, greedy in batch:
        proposals = (greedy[1:8] if greedy else [0]*7).copy()
        if right < width-1:
            proposals[right] = (proposals[right] + 1) % 131072
        raw.extend(struct.pack(f"<{len(prompt)+11}I", len(prompt), length, *prompt,
                               width, right, *proposals))
    proc = subprocess.run([BUILD / "replay.exe", "--model", MODEL], input=raw,
                          capture_output=True, timeout=480)
    check(proc.returncode == 0, (proc.stderr, len(proc.stdout)//(length*4)))
    check(len(proc.stdout) == 4*len(batch)*length, "Partial output")
    return [list(struct.unpack_from(f"<{length}I", proc.stdout, i*length*4))
            for i in range(len(batch))]


j = judge()
with exclusive(j):
    ctl = j.Engine(CONTROL)
    try:
        reference = [ctl.generate(p, length)[0] for p in prompts]
    finally:
        ctl.close()
    seq = run([(p, 1, 0, []) for p in prompts])
    check(seq == reference, "Forced single-row decoding differs from 055")
    batch = [(p, w, a, seq[prompts.index(p)]) for p, w, a in cases]
    outputs = run(batch)
    for (p, w, a, exact), got in zip(batch, outputs):
        check(exact == got, (len(p), w, a, exact, got))
    print(f"PASS | {len(batch)} forced batches | widths 1-8 | accepted 0-7 | "
          f"{len(batch)*length} tokens | greedy follow-up at ring, KV and note boundaries")
