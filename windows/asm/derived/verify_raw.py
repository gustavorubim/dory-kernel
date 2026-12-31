"""Bit comparisons on development tokens only. Never judged or used for training."""
import json
import numpy as np

from evaluate import (BUILD, CONTROL, CONTROL_EXE, EXE, HERE, NOTES, check, digest, engine,
                      exclusive, records, session_check, stage, timestamp)
from baseline import write_once
from test_formats import check_model
from lab import MODEL

DATA = HERE / "fixtures/development.json"
# Use the length/position grid from the 047 development study. Do not reuse its
# mutable data sources. Include extra 5..8-row cases after full 256-token chunks.
LENGTHS = (1,2,3,4,5,6,7,8,9,15,16,63,127,248,255,256,257,264,511,512,513,520,521,1024,2053,4096)
BOUNDARIES = (254,255,256,257,511,512,519,520)


def cases():
    check(digest(DATA) == records()[0]["identity"]["development"], "Wrong development fixture")
    groups = json.loads(DATA.read_text())
    words = sum(groups, []) * 8
    for n in LENGTHS:
        positions = sorted({0, n//2, n-1, *(t for t in BOUNDARIES if t < n)})
        yield "grid", words[:n], positions
    for offset in (0, 233):
        for prefix in (0, 256, 768, 3840):
            for tail in (5, 6, 7, 8):
                n = prefix+tail
                yield "wide", words[offset:offset+n], list(range(prefix, n))


def verify(j, trial, only_grid=False):
    suite = [case for case in cases() if not only_grid or case[0] == "grid"]
    result = {}
    refs = []
    for tree in (CONTROL, trial):
        side = "control" if tree == CONTROL else "trial"
        with engine(j, tree) as e:
            for k, (section, ids, offsets) in enumerate(suite):
                row = result.setdefault(section, dict(requests=0, positions=0, values=0,
                    different_bits=0, different_values=0, top1_mismatch=0, max_abs=0.0))
                logits = e.logits(ids, offsets)
                check(logits.shape == (len(offsets), 131072), "Wrong logits shape")
                check(np.isfinite(logits).all(), "Nonfinite raw logit")
                if side == "control":
                    refs.append(logits)
                else:
                    ref = refs[k]
                    row["requests"] += 1
                    row["positions"] += len(offsets)
                    row["values"] += logits.size
                    row["different_bits"] += int(np.count_nonzero(logits.view(np.uint32) != ref.view(np.uint32)))
                    row["different_values"] += int(np.count_nonzero(logits != ref))
                    row["top1_mismatch"] += int(np.count_nonzero(logits.argmax(1) != ref.argmax(1)))
                    row["max_abs"] = max(row["max_abs"], float(np.max(np.abs(logits-ref))))
                if k+1 in (len(LENGTHS), len(suite)):
                    print(side, section, "completed", k+1, "requests", flush=True)
    check(result["grid"]["values"] == 16777216, "Missing 047 positions")
    if not only_grid:
        check(result["wide"]["positions"] == 208, "Missing wide positions")
    return result


def accepted():
    j = session_check()
    check_model(MODEL)
    check(digest(CONTROL_EXE) == EXE, "Changed 055 control")
    r = next(row for row in reversed(records()) if row["verdict"] == "merge")
    folder = BUILD / "accepted" / r["id"]
    identity = json.loads((folder / "identity.json").read_text())
    meta = identity["build"]
    check(identity["revision"] == r["revision"] and all(
        meta[k] == r["build"][k] for k in ("text","cubin","assembly")), "Wrong accepted artifact")
    note = NOTES / ("raw-" + r["id"] + ".json")
    check(not note.exists(), "Already checked this build")
    data = dict(id=r["id"], revision=r["revision"], control=EXE, cubin=meta["cubin"],
                development=digest(DATA), start=timestamp())
    with exclusive(j), stage(folder, meta) as trial:
        data["comparisons"] = verify(j, trial)
    data["end"] = timestamp()
    write_once(note, data)
    print(data["comparisons"])
    check(all(x["different_bits"] == 0 for x in data["comparisons"].values()), "Raw mismatch")


if __name__ == "__main__":
    accepted()
