"""Compare every output row with independent E4M3 decoding, using bounded host RAM."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, MODEL, ROOT, check


def tensor(name):
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    path = MODEL / index["weight_map"][name]
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        info = json.loads(f.read(size))[name]
    dtype = "<u2" if info["dtype"] == "BF16" else "u1"
    return np.memmap(path, dtype, "r", 8 + size + info["data_offsets"][0], tuple(info["shape"]))


def reference(w, s, x):
    code = np.arange(256)
    e, m = code // 8 % 16, code % 8
    fp8 = (np.where(e == 0, m / 512, (1 + m / 8) * 2.**(e-7))
           * np.where(code >= 128, -1, 1)).astype("<f4")
    scores = np.empty(len(w), "<f4")
    for lo in range(0, len(w), 512):
        part = fp8[w[lo:lo+512]].reshape(-1, 96, 8, 4) * x.reshape(96, 8, 4)
        acc = np.zeros((len(part), 96, 4), "<f4")
        for i in range(8):
            acc += part[:, :, i, :]
        sums = acc[:, :, 0] + acc[:, :, 1] + acc[:, :, 2] + acc[:, :, 3]
        sums *= (s[lo:lo+512].astype("<u4") << 23).view("<f4")
        total = np.zeros(len(part), "<f4")
        for i in range(96):
            total += sums[:, i]
        scores[lo:lo+len(part)] = total
    return scores


def state():
    data = np.fromfile(ROOT / "build/trace/out51.f32", "<f4").reshape(-1, 3072)[-1]
    scale = (tensor("model.norm_f.weight").astype("<u4") << 16).view("<f4")
    return data / np.sqrt((data * data).mean() + np.float32(1e-5)) * scale


def verify():
    x = state()
    out = subprocess.check_output([BUILD / "head.exe", "--model", MODEL, "--loops", "2",
                                   "--ctx", "4096"], input=x.tobytes(), timeout=30)
    actual = np.frombuffer(out, "<f4")
    expected = reference(tensor("lm_head.weight"), tensor("lm_head.weight_scale"), x)
    check(np.isfinite(actual).all(), "Nonfinite scores")
    np.testing.assert_array_equal(actual.view("<u4"), expected.view("<u4"))
    print(f"PASS | {len(actual)} exact MXFP8 scores | greedy token {actual.argmax()}")


if __name__ == "__main__":
    verify()
