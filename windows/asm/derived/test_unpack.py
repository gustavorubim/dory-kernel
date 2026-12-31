"""CPU proof for the integer edits in D010. No inference, model inputs or CUDA calls."""
from difflib import SequenceMatcher
import re
import subprocess

import numpy as np
from evaluate import HERE, records


def read(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:windows/asm/derived/{path}"],
                                   cwd=HERE).decode().splitlines()


def run(lines, initial):
    """Evaluate the small straight-line integer subset in the edited regions."""
    regs = dict(initial)
    for line in lines:
        op, args = line.strip().rstrip(";").split(None, 1)
        out, *inputs = args.split(", ")
        x, *rest = [regs[i] if i.startswith("%") else int(i, 0) for i in inputs]
        if op == "mul.wide.u16":
            value = x * (rest[0] & 65535)
        elif op == "mul.lo.u32":
            value = x * rest[0]
        elif op == "cvt.u32.u16":
            value = x & 65535
        elif op in ("shl.b16", "shl.b32"):
            value = x << rest[0]
        elif op == "shr.u32":
            value = x >> rest[0]
        elif op == "and.b32":
            value = x & (rest[0] & 0xffffffff)
        elif op == "or.b32":
            value = x | rest[0]
        elif op == "prmt.b32":
            y, selectors = rest
            value = np.zeros_like(x)
            for i in range(4):
                k = (selectors >> (4*i)) & 15
                assert k < 8
                byte = ((x if k < 4 else y) >> (8*(k % 4))) & 255
                value |= byte << (8*i)
        elif op == "lop3.b32":
            y, z, lut = rest
            value = np.zeros_like(x)
            for k in range(8):
                if lut & (1 << k):
                    value |= (x if k & 4 else ~x) & (y if k & 2 else y ^ 0xffffffff) & (z if k & 1 else ~z)
        else:
            raise ValueError(op)
        regs[out] = value & (65535 if op == "shl.b16" else 0xffffffff)
    return regs


def verify(rev, name):
    path = f"src/gpu/tile_{name}.ptx"
    old, new = read(rev+"^", path), read(rev, path)
    n = np.arange(65536, dtype=np.uint32)
    init = {}
    # Assign distinct values to registers. For turned weights test all pairs
    # of bytes, varying the two inputs independently in both byte positions.
    for reg in set(re.findall(r"%rs?\d+", "\n".join(old))):
        i = int(re.search(r"\d+", reg)[0])
        v = n + 241*i
        if name == "nvfp4_down":
            v = ((n if reg.startswith("%rs") else n >> 8) + 17*i) & 255
        if name == "mxfp8_down" and reg.startswith("%rs"):
            b = ((n if i % 2 else n >> 8) + 17*i) & 255
            v = b | ((b ^ (i+27)) << 8)
        init[reg] = v & 65535 if reg.startswith("%rs") else v
    for line in old:
        m = re.match(r"\s*cvt.u32.u16\s+(%r\d+), (%rs\d+);", line)
        if m:
            init[m[1]] = init[m[2]]
    checked = 0
    for tag, i, j, k, l in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "insert" and ".reg" in new[k+1]):
            continue
        left, right = run(old[i:j], init), run(new[k:l], init)
        outputs = re.findall(r"lop3.b32\s+(%r\d+),", "\n".join(new[k:l]))
        assert outputs and all(any(re.search(r"\s"+r+",", s) for s in old[i:j]) for r in outputs)
        for reg in outputs:
            np.testing.assert_array_equal(left[reg], right[reg], err_msg=f"{name} {reg}")
            checked += 1
    assert checked == 16
    print(name, checked, "registers x", len(n), "values matched")


if __name__ == "__main__":
    rev = next(r["revision"] for r in records() if r["id"] == "D010" and r["verdict"] == "merge")
    for fmt in ("mxfp8", "mxfp8_down", "nvfp4", "nvfp4_down"):
        verify(rev, fmt)
