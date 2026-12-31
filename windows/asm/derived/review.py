"""Review a frozen checkpoint. Reporting data never enters the promotion ledger."""
import json
import statistics
import struct

from evaluate import (BUILD, CONTROL, CONTROL_EXE, EXE, HERE, NOTES, SEVEN, check, digest,
                      exclusive, git, paired, records, sections, session_check, stage, timestamp)
from baseline import write_once
from verify_raw import verify
from lab import MODEL
from test_formats import check_model


def host_addresses(exe):
    """Allow only relocated RIP-relative references to the two tables after the fatbin."""
    def image(p):
        data = p.read_bytes()
        u16 = lambda k: struct.unpack_from("<H", data, k)[0]
        u32 = lambda k: struct.unpack_from("<I", data, k)[0]
        pe = u32(60)
        start = pe + 24 + u16(pe + 20)
        hdr = {data[i:i+8].rstrip(b"\0"): (u32(i+12), u32(i+8))
               for i in range(start, start+40*u16(pe+6), 40)}
        return sections(p)[".text"], hdr

    a, old = image(CONTROL_EXE)
    b, new = image(exe)
    check(old[b".text"] == new[b".text"] and len(a) == len(b), "Different x64 layout")
    fixed = bytearray(b)
    changes = 0
    for i in range(3, len(a)-3):
        if a[i-3:i] not in (b"\x48\x8d\x0d", b"\x48\x8d\x35", b"\x48\x8b\x05",
                            b"\x48\x8b\x0d", b"\x4c\x8b\x15"):
            continue
        if b[i-3:i] != a[i-3:i] or a[i:i+4] == b[i:i+4]:
            continue
        rip = old[b".text"][0] + i + 4
        x = rip + struct.unpack_from("<i", a, i)[0]
        y = rip + struct.unpack_from("<i", b, i)[0]
        for table in (b".nvFatBi", b".fptable"):
            base, size = old[table]
            if 0 <= x-base < size and new[table] == (base+y-x, size):
                fixed[i:i+4] = a[i:i+4]
                changes += 1
                break
    check(fixed == a, "Host differs beyond the checked table displacements")
    return changes


def report():
    j = session_check()
    check_model(MODEL)
    rows = records()
    checkpoint = rows[-1]["id"]
    frozen = next(r for r in reversed(rows) if r["verdict"] in ("merge", "baseline"))
    folder = BUILD / "accepted" / frozen["id"]
    identity = json.loads((folder / "identity.json").read_text())
    meta = identity["build"]
    check(git(HERE, "branch", "--show-current") == "win-asm/055-best", "Wrong checkout")
    check(not git(HERE, "diff", "--name-only", frozen["revision"], "HEAD", "--", "src", "build.cmd"),
          "Unreviewed edits")
    check(revision_ok(frozen, identity, meta), "Wrong accepted binary")
    check(digest(CONTROL_EXE) == EXE and digest(folder / "src/guesser.bin") == SEVEN,
          "Changed control or seven_all")
    record = dict(start=timestamp(), through=checkpoint, accepted=frozen["id"],
                  revision=frozen["revision"], exe=meta["exe"], cubin=meta["cubin"],
                  control=EXE, weights=SEVEN, relocated=host_addresses(folder / "build/dory.exe"))
    dest = NOTES / ("review-" + checkpoint + ".json")
    check(not dest.exists(), "Review already recorded")
    with exclusive(j), stage(folder, meta) as trial:
        record["raw"] = verify(j, trial)
        if any(x["different_bits"] for x in record["raw"].values()):
            write_once(NOTES / ("mismatch-" + checkpoint + ".json"), record)
            raise SystemExit("Review required. Raw outputs differ from 055.")
        print("Fresh paired Windows 055 control", flush=True)
        record["control_self"] = aa = paired(j, CONTROL, CONTROL)
        print("Maximum control deviation", aa["max_deviation"], flush=True)
        if aa["max_deviation"] > .05:
            write_once(NOTES / ("noise-" + checkpoint + "-" + record["start"][:19].replace(":", "") + ".json"), record)
            raise SystemExit("Review required. Control noise above 5%.")
        print("Frozen 055 against", frozen["id"], flush=True)
        record["comparison"] = comp = paired(j, CONTROL, trial)
        print(comp["reference"], comp["candidate"], comp["median"], comp["wins"], flush=True)
        left, right = [], []
        for i in range(3):
            order = [(CONTROL, left), (trial, right)]
            for tree, runs in (order[::-1] if i % 2 else order):
                j.cool_down()
                runs.append(j.speed_run(j.Engine, tree, "holdout"))
            print("Reporting pair", i+1, flush=True)
        ratios = [j.score(y, x) for x, y in zip(left, right)]
        record["holdout"] = dict(a=left, b=right, reference=j.median(left), candidate=j.median(right),
                                 ratios=ratios, median=statistics.median(ratios))
        record["end"] = timestamp()
    write_once(dest, record)
    print(dest)


def revision_ok(frozen, identity, meta):
    return identity["revision"] == frozen["revision"] and all(
        meta[k] == frozen["build"][k] for k in ("text", "cubin", "assembly"))


if __name__ == "__main__":
    report()
