"""Validate full teacher trajectories and write masked turn records with 508 prior positions."""
import argparse
import collections
import json
import struct
import numpy as np
from lab import LAB, HERE, INIT, SOURCES, digest
from play import DATA, load, verify_passes
from scenarios import STOP


def base_targets():
    # Count every first proposal opportunity before vocabulary masking, excluding both test splits.
    texts = targets = 0
    for s, source in enumerate(SOURCES):
        data = np.fromfile(source.with_suffix(".tokens"), "<i4")
        j, index = 0, 0
        while j + 2 < len(data):
            size, prompt = map(int, data[j:j+2])
            assert size >= prompt > 0
            if j + 2 + size > len(data):
                break
            n = size - 1
            if s >= 3 or index % 50 not in (0, 25):
                for skip in range(0, max(1, n - 128), 384):
                    rows, first = min(n - skip, 512), max(prompt - skip, 128 if skip else 0)
                    if rows - first >= 8:
                        targets += rows - first
                        texts += 1
            index += 1
            j += 2 + size
    assert texts == 33566, texts
    return targets


def phases(tokens):
    phase = "thinking"
    for token in tokens:
        if token == 14:
            phase = "call"
        yield "stop" if token in STOP else phase
        if token in (13, 15):
            phase = "answer"


def rows(name):
    cfg = json.loads((DATA / f"{name}.config.json").read_text())
    assert cfg["capture"] and cfg["split"] == "train" and cfg["weights"] == "R"
    assert cfg["engine"] == "trace" and cfg["source"] is None and cfg["kind"] == "agent"
    meta = json.loads((DATA / f"{name}.summary.json").read_text())
    assert digest(DATA / f"{name}.jsonl") == meta["hash"]
    with (DATA / f"{name}.features").open("rb") as f:
        for task in load(name):
            assert task["id"].startswith("train-")
            for request in task["requests"]:
                prompt, out = request["prompt"], request["out"]
                verify_passes(out, request["passes"])
                n, used, skip = struct.unpack("<iii", f.read(12))
                assert skip == max(0, len(prompt) - 509) and used == len(prompt) - skip
                assert n == used + len(out) - 1 and n <= 2048 and used > 0
                payload = f.read(n * 4608)
                assert len(payload) == n * 4608
                yield task, request, n, used, skip, payload
        assert f.read(1) == b""


def features_ok(payload, n):
    a = np.frombuffer(payload, "u1").reshape(n, 3, 1536)
    assert (a & 15).min() > 0 and (a >> 4).min() > 0
    assert (a != 0x88).any(axis=2).all()
    # An entire copied row across different depths suggests a capture error.
    assert (a[:, 0] != a[:, 1]).any(axis=1).all() and (a[:, 1] != a[:, 2]).any(axis=1).all()


def write(names, dest, audit=False, max_targets=0):
    targets = base_targets()
    known = np.zeros(131072, bool)
    known[np.fromfile(INIT, "<i4", 18072, offset=8)] = True
    expanded = known.copy()
    expanded[14:18] = True
    tasks, ids = set(), set()
    counts = collections.Counter()
    phase = collections.Counter()
    markers = collections.Counter()
    base = LAB / dest
    max_context = 0
    with base.with_suffix(".tokens").open("xb") as ft, base.with_suffix(".states4").open("xb") as fs:
        for name in names:
            for task, r, n, used, skip, payload in rows(name):
                if audit or counts["turns"] % 53 == 0:
                    features_ok(payload, n)
                if not r["ended"] or len(r["out"]) < 9:
                    counts["skipped"] += 1
                    continue
                if max_targets and counts["targets"] >= max_targets and task["id"] not in tasks:
                    continue
                key = task["id"], r["turn"], r["step"]
                assert key not in ids
                ids.add(key)
                tasks.add(task["id"])
                max_context = max(max_context, len(r["prompt"]) + len(r["out"]))
                tokens = r["prompt"][skip:] + r["out"]
                assert len(tokens) == n + 1 and tokens[-1] in STOP
                assert tokens[used:] == r["out"] and tokens[used-1] == r["prompt"][-1]
                targets_here = r["out"][1:]
                assert len(targets_here) == n - used
                phase.update(list(phases(r["out"]))[1:])
                markers.update(t for t in targets_here if t in (14, 15, 16, 17))
                counts["targets"] += len(targets_here)
                counts["known"] += int(known[targets_here].sum())
                counts["expanded"] += int(expanded[targets_here].sum())
                counts["turns"] += 1
                counts["follows_tool"] += int(r["step"] > 0)
                counts["follows_user"] += int(r["turn"] > 0 and not r["step"])
                counts["rows"] += n
                ft.write(np.asarray([n+1, used, *tokens], "<i4").tobytes())
                fs.write(payload)
    assert counts["follows_tool"] > 0 and counts["follows_user"] > 0
    assert counts["targets"] > 0 and counts["expanded"] >= counts["known"] > 0
    assert counts["expanded"] - counts["known"] == sum(markers.values())
    assert counts["rows"] * 4608 == base.with_suffix(".states4").stat().st_size
    copies = min(4, max(1, round(targets * .25 / counts["targets"])))
    share = copies * counts["targets"] / (targets + copies * counts["targets"])
    summary = dict(sources=names, tasks=len(tasks), max_context=max_context, **counts,
                   phase=phase, markers=markers, original=targets, copies=copies, share=share,
                   tokens_sha=digest(base.with_suffix(".tokens")), states_sha=digest(base.with_suffix(".states4")))
    base.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("names", nargs="*")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--max-targets", type=int, default=0)
    a = p.parse_args()
    if a.dest == "base":
        print(base_targets())
    else:
        write(a.names, a.dest, a.audit, a.max_targets)
