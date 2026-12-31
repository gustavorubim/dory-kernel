"""Validate packed weights on samples and error radii on every row."""
import subprocess
import numpy as np
from head import BUILD, MODEL, tensor, check
from lab import exclusive, judge


def verify():
    with exclusive(judge()):
        data = subprocess.check_output([BUILD / "prepare.exe", "--model", MODEL], timeout=40)
        ids = subprocess.check_output([BUILD / "selection.exe", "--model", MODEL], timeout=40)
        np.testing.assert_array_equal(np.frombuffer(ids, "<i4"), [7, 0, 0, 0])
        print("PASS | lower-id ties, shortlist overflow and missed threshold")
    least = int.from_bytes(data[:4], "little")
    radii = np.frombuffer(data, "<f4", 131072, offset=4)
    pos = 4 + radii.nbytes
    code = np.arange(256)
    e, m = code // 8 % 16, code % 8
    fp8 = (np.where(e == 0, m / 512, (1 + m / 8) * 2.**(e-7))
           * np.where(code >= 128, -1, 1)).astype("<f4")
    w, s = tensor("lm_head.weight"), tensor("lm_head.weight_scale")
    peak = 0
    for lo in range(0, len(w), 512):
        v = fp8[w[lo:lo+512]].reshape(-1, 96, 32)
        v *= (s[lo:lo+512].astype("<u4") << 23).view("<f4")[:, :, None]
        sizes = np.abs(v).max(2).view("<u4") >> 20
        peak = max(peak, int(sizes.max()))
        sizes = np.maximum(sizes, least)
        step = ((sizes << 20).view("<f4") / 16)[:, :, None]
        q = np.floor(v / step + 16).clip(0, 31)
        err = (v - (q - 15.5) * step).astype(np.float64)
        exact = np.sqrt(np.sum(err * err, axis=(1, 2)))
        bound = radii[lo:lo+512]
        check(((bound >= exact) & (bound <= exact * 1.0011)).all(), f"Invalid radius at {lo}")
        for r in range((-lo) % 4093, len(v), 4093):
            codes = q[r].astype(np.uint8).ravel()
            high = (codes[::2] >> 1) | ((codes[1::2] >> 1) << 4)
            low = np.packbits(codes & 1, bitorder="little")
            packed = high.tobytes() + low.tobytes() + (sizes[r] - least).astype(np.uint8).tobytes()
            check(data[pos:pos+len(packed)] == packed, f"Packed mismatch row {lo+r}")
            pos += len(packed)
    check(least == ((peak >> 3) - 31) << 3 and pos == len(data), "Step range or length mismatch")
    print("PASS | 131072 conservative row radii | 33 packed rows | minimum step code", least)


if __name__ == "__main__":
    verify()
