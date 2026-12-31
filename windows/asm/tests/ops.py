"""Check dispatch recording without executing the list on the GPU."""
from pathlib import Path
import struct
import subprocess
import sys
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, MODEL, check, exclusive, judge


def verify():
    with exclusive(judge()):
        data = subprocess.check_output([BUILD / "record.exe", "--model", MODEL], timeout=45)
    check(len(data) % 176 == 0, "Misaligned descriptor")
    ops = [data[i:i+176] for i in range(0, len(data), 176)]
    count = Counter(op[0] for op in ops)
    print(len(ops), "operations", sorted(count.items()))
    check(count[6] == count[7] == count[11] == count[12] == 34, "Recurrent depth")
    check(count[10] == 9 and count[9] == 18 and count[16] == 33, "Attention and MLP depth")
    check(count[15] == 78 and count[17] == 3 and count[18] == 1, "Draft stages")
    for i, op in enumerate(ops):
        if op[0] == 2:
            fmt, wait, relu, turned, scoring, rows, cols, istr, ostr = struct.unpack_from("<I4B4I", op, 4)
            w, s = struct.unpack_from("<QQ", op, 40)
            check((rows <= ostr and cols <= istr) and (rows == 131072 or w and (s or fmt == 2)),
                  f"Invalid matrix {i}")
    print("PASS | 76 layer visits, two shared iterations, 78 draft steps")


if __name__ == "__main__":
    verify()
