"""Model identity and exact products for the D013 through D018 conversions."""
import hashlib
import itertools

import numpy as np

# Generated locally from the two shards and configuration inspected for D018.
FILES = {
    "config.json": "93cfcca67b13f3275e499d8892f1b913bf2d43e77187f2ea13a78cabd1aa185d",
    "model-00001-of-00002.safetensors": "39875ec0cc6e97bec5ed1a2834010f3366e7f97a02b4a072be1de9a9e7450376",
    "model-00002-of-00002.safetensors": "5a949eb7344ac73695a9db08d4d4e03df40419d15aed66b643b9ad689ae2d1e6",
}


def check_model(directory):
    for name, expected in FILES.items():
        with (directory / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Unqualified {name}. Recheck FP8 codes and scale ranges before use.")


def equal(old, new):
    np.testing.assert_array_equal(old.view(np.uint32), new.view(np.uint32))


def check_fp8():
    q = np.arange(256, dtype=np.uint32)
    q = q[(q & 127) != 127]  # no NaN codes in these layers
    original = (((q & 127) << 20) | ((q & 128) << 24)).view(np.float32)
    e = ((q >> 3) & 15).astype(int)
    x = np.where(e == 0, 0, 1) + (q & 7)/8
    x *= np.exp2(np.maximum(e, 1) - 7)
    native = np.where(q & 128, -x, x).astype(np.float16)
    restored = (native * np.float16(2.**-8)).view(np.uint16)
    np.testing.assert_array_equal(restored, ((q & 127) << 7) | ((q & 128) << 8))
    for s in range(97, 120):
        scale = np.float32(2.**(s-127))
        for active in (0, 1):
            equal(original * (scale * np.float32(2.**100 * active)),
                  native.astype(np.float32) * (scale * np.float32(2.**-20 * active)))
        if 113 <= s <= 118:
            equal((original * scale) * np.float32(2.**100),
                  (native * np.float16(scale)).astype(np.float32) * np.float32(2.**-20))
    for fields in itertools.product(range(113, 119), repeat=4):
        packed = (int.from_bytes(bytes(fields), "little") - 0x70707070) << 2
        for j, s in enumerate(fields):
            bits = ((packed >> (8*j)) & 255) << 8
            if bits != np.float16(2.**(s-127)).view(np.uint16):
                raise ValueError("Scale carry across byte positions")


def check_fp4():
    n = np.arange(16, dtype=np.uint32)
    raw = (((n & 7) << 22) | ((n & 8) << 28)).view(np.float32)
    half = (((n & 7) << 9) | ((n & 8) << 12)).astype(np.uint16).view(np.float16)
    scale = (np.arange(256, dtype=np.uint32) << 20).view(np.float32) * np.float32(2.**120)
    for active in (0, 1):
        equal(raw * (scale[:, None] * np.float32(2.**100 * active)),
              half.astype(np.float32) * (scale[:, None] * np.float32(2.**-12 * active)))
    positive = scale[:127, None]
    equal((raw * positive) * np.float32(2.**100),
          (half * positive.astype(np.float16)).astype(np.float32) * np.float32(2.**-12))


if __name__ == "__main__":
    from evaluate import MODEL
    check_model(MODEL)
    check_fp4()
    check_fp8()
    print("PASS | pinned model, exact FP4 and FP8 products, signed zeros and packed scales")
