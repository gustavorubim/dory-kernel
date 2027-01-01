"""Count tool delimiter positions actually covered inside a verified draft prefix."""
import collections
import json
import sys
from lab import HERE
from play import load


def inspect(name):
    n = collections.Counter()
    for t in load(name):
        for r in t["requests"]:
            ids = r["out"]
            total = 0
            for p in r["passes"]:
                i, accepted = p["pass"], p["accepted"]
                for j in range(p["delivered"]):
                    if ids[i+j] not in (14, 15):
                        continue
                    event = "open" if ids[i+j] == 14 else "close"
                    total += 1
                    n["positions"] += 1
                    n[event] += 1
                    if j < accepted:
                        n["accepted"] += 1
                        n[event+"_accepted"] += 1
                        n["copy" if p["source"] == 2 else "neural"] += 1
                        if accepted > j+1:
                            n["continued"] += 1
                    elif j < len(p["pick"]):
                        n["rejected_at_marker"] += 1
                    else:
                        n["outside_proposal"] += 1
            assert total == sum(v in (14,15) for v in ids[1:])
    return dict(n)


if __name__ == "__main__":
    dest = HERE / "boundaries.json"
    results = json.loads(dest.read_text()) if dest.exists() else {}
    for name in sys.argv[1:]:
        results[name] = inspect(name)
        print(name, results[name])
    dest.write_text(json.dumps(results, indent=2) + "\n")
