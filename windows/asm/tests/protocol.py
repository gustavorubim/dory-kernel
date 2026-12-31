"""Same requests on two separate processes. Run only for correctness."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, CONTROL, MODEL, ROOT, check, exclusive, judge

exe = BUILD / ("diagnostic.exe" if "--diagnostic" in sys.argv else "dory.exe")
base = ROOT / "build/trace"
info = json.loads((base / "names.json").read_text())
prompt = info["ids"]
fresh = json.loads((ROOT / "build/fresh.json").read_text())
long = (sum(fresh, []) * 8)[:4096]
j = judge()


def run(binary, chat=False, stop=()):
    args = [binary, "--model", MODEL, "--loops", "2", "--ctx", "4096"]
    requests = [dict(op="generate", n=32, prompt=prompt)]
    if chat:
        args += ["--chat", "1"]
        requests = [dict(op="chat_generate", n=32, prompt=prompt, stop_ids=stop),
                    dict(op="chat_generate", n=8, prompt=prompt, stop_ids=[])]
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        directory = Path(tmp)
        if not chat:
            requests += [dict(op="trace", prompt=prompt, dir=str(directory)),
                         dict(op="logits", prompt=long[:257], positions=[0, 4, 255, 256],
                              out=str(directory / "chunk.f32")),
                         dict(op="generate", n=32, prompt=prompt)]
        raw = "".join(json.dumps(r) + "\n" for r in requests)
        p = subprocess.run(args, input=raw, capture_output=True, text=True, timeout=80)
        check(p.returncode == 0, f"{p.returncode} {p.stderr[:500]}")
        messages = [json.loads(line) for line in p.stdout.splitlines()]
        ready = messages.pop(0)
        check(ready == ({"ready": True, "chat_v1": True} if chat else {"ready": True}), ready)
        outputs = []
        for req in requests:
            if chat:
                prefill = messages.pop(0)
                check(prefill["prefill"] and prefill["prompt_tokens"] == len(prompt)
                      and 0 < prefill["seconds"] < 60, prefill)
            tokens = []
            while messages and "token" in messages[0]:
                tokens.append(messages.pop(0)["token"])
            check(messages.pop(0) == {"done": True}, "Missing done")
            outputs.append(tokens)
        check(not messages, "Unexpected extra response")
        if not chat:
            check(outputs[0] == outputs[-1] and len(outputs[0]) == 32, "Unexpected reset")
            arrays = {k: np.fromfile(directory / (k + ".f32"), "<f4")
                      for k in info["names"] + ["logits", "chunk"]}
            return outputs[0], arrays
        return outputs


with exclusive(j):
    expected, golden = run(CONTROL / "windows/build/dory.exe")
    actual, got = run(exe)
    check(expected == actual, "Generated tokens differ")
    for name, a in golden.items():
        b = got[name]
        err = np.linalg.norm(a - b) / np.linalg.norm(a)
        if err > 0 and name in ("in0", "state0", "state1", "out51", "logits", "chunk"):
            print(name, "relative L2", err, "max absolute", np.max(abs(a-b)))
        check(err < 0.01, name)
    print("PASS | JSON, reset, trace, logits | identical float arrays",
          sum(np.array_equal(golden[k], v) for k, v in got.items()), "/", len(got))
    for i in (0, 4):
        result = run(exe, True, [expected[i]])
        check(result == [expected[:expected.index(expected[i])+1], expected[:8]], result)
    print("PASS | chat prefill, first-token and interior stops, no extra tail, next request")
