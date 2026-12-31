"""Exhaustive bit comparison, including E4M3 NaNs and signed zero."""
import re
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, check, exclusive, judge


def bits(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def expected():
    for i in range(16):
        yield bits((0., .5, 1., 1.5, 2., 3., 4., 6.)[i & 7]) | ((i >> 3) << 31)
    for i in range(256):
        e, m = (i >> 3) & 15, i & 7
        value = (1 + m / 8) * 2**(e-7) if e else m / 512
        yield (0x7fc00000 if (i & 127) == 127 else bits(value)) | ((i >> 7) << 31)
    for i in range(65536):
        yield i << 16


def verify():
    imports = (BUILD / "formats.imports").read_text().lower()
    check(set(re.findall(r"^\s*(\w+\.dll)\s*$", imports, re.M)) == {"kernel32.dll", "nvcuda.dll"},
          "Unexpected dependency")
    with exclusive(judge()):
        data = subprocess.check_output([BUILD / "formats.exe"], timeout=20)
    check(len(data) == 65808 * 4, f"Received {len(data)} bytes")
    got = struct.unpack("<65808I", data)
    for i, (a, b) in enumerate(zip(got, expected(), strict=True)):
        check(a == b, f"code {i} got {a:08x}, expected {b:08x}")
    print(f"PASS | {len(got)} exact bit patterns | {len(data)} bytes | Win32 + CUDA driver")


if __name__ == "__main__":
    verify()
