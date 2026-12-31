"""Check the actual proposed words, calibration and suffix-copy choices."""
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from lab import BUILD, HERE, MODEL, ROOT, check, exclusive, judge

items = json.loads((ROOT / "build/fresh.json").read_text())
stream = sum(items, [])
cases = [(p, 48) for p in items[:4]] + [(stream[:521], 48), (stream[:7]*8, 48)]
prices = np.array([0.09, 0.15, 0.21, 1.29, 1.38, 1.41, 1.47], np.float32)
chance = np.fromfile(HERE.parent / "src/guesser.bin", "<f4", count=7*12,
                     offset=20+7*11*4).reshape(7, 12)


def choose(text, room, guesses, calibrated):
    gain = 0.0
    pick = ()
    origin = "single"

    def price(words, confidence, source):
        nonlocal gain, pick, origin
        total, prob = np.float32(0), np.float32(1)
        for j in range(min(room, len(words))):
            prob *= np.float32(confidence[j])
            total += prob
            if total - prices[j] > gain:
                gain, pick, origin = total - prices[j], tuple(words[:j+1]), source

    if guesses:
        price(guesses, calibrated, "seven_all")
        for k in (3, 2):
            for at in range(len(text)-1, k-1, -1):
                if text[at-k:at] == text[-k:]:
                    wrong = np.float32(0.4 if k == 3 else 0.65)
                    if text[at] == guesses[0]:
                        wrong *= np.float32(1) - calibrated[0]
                    price(text[at:], [np.float32(1)-wrong] + [0.85]*6, f"copy{k}")
                    return pick, origin
    return pick, origin


def run(name):
    inputs = b"".join(struct.pack(f"<{len(p)+2}I", len(p), n, *p) for p, n in cases)
    out = subprocess.run([BUILD / name, "--model", MODEL], input=inputs,
                         capture_output=True, timeout=240)
    check(out.returncode == 0, (out.returncode, out.stderr[-150:]))
    counters = Counter()
    records = {}
    off = cur = 0
    for case, (p, n) in enumerate(cases):
        tokens = list(struct.unpack_from(f"<{n}I", out.stdout, off))
        off += n*4
        i, right = 1, 0
        while i < n:
            record = struct.unpack_from("<5I7I7f7I", out.stderr, cur)
            cur += 104
            size, left, row, count, width = record[:5]
            check((size, left, row) == (len(p)+i, n-i, right), "Wrong resume row")
            room = min(left-1, 7)
            words = record[5:5+count]
            conf = np.array(record[12:12+count], "<f4")
            check(all(c in chance[j] for j, c in enumerate(conf)), "Unknown bin")
            extend = room > 3 and np.prod(conf[:3]) >= np.float32(0.55)
            check(count == (7 if extend else 3 if room else 0), "Extension policy")
            pick, source = choose(p + tokens[:i], room, words, conf)
            check(width == len(pick)+1 and record[19:19+len(pick)] == pick, "Pricing")
            counters[source] += 1
            counters[count] += 1
            records[case, i] = (words, tuple(conf), pick)
            right = 0
            for token in pick:
                if tokens[i+right] != token:
                    break
                right += 1
            i += right + 1
    check(off == len(out.stdout) and cur == len(out.stderr), "Unexpected audit output")
    print(name, counters)
    check(counters[3] and counters[7] and counters["seven_all"], "Unexercised drafter")
    return out.stdout, records


with exclusive(judge()):
    a, oracle = run("policy_bridge.exe")
    b, actual = run("policy.exe")
    check(a == b, "Final tokens do not agree")
    common = oracle.keys() & actual.keys()
    for j, key in enumerate(("guesses", "bins", "proposals")):
        diff = [k for k in sorted(common) if oracle[k][j] != actual[k][j]]
        print(key, len(diff), "differences in", len(common), "shared decisions")
        if diff:
            k = diff[0]
            print(k, oracle[k][j], actual[k][j])
    check(actual == oracle, "Investigate draft decisions before qualification")
    print("PASS | deployed seven_all, calibration, conditional extension, pricing, resume row")
