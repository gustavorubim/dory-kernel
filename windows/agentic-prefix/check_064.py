"""Check the two pinned CUDA launchers and the 064 boundary records without GPU inference."""
import argparse
import hashlib
import json
import subprocess as sp
import tempfile
from pathlib import Path
from build import BUNDLED, HERE, LAB, PREFIX, REVISIONS, ROOT, instrument
import stage
from trial import select_weights, verify


def sources():
    assert BUNDLED == {"cuda":"M","cuda064":"R","asm":"S"}
    assert len(set(PREFIX.values()))==len(BUNDLED)
    for target,key in BUNDLED.items():
        assert select_weights(target,"bundled")==key
        assert select_weights(target,"R")=="R" and select_weights(target,"D4")=="D4"
    for engine,rev in REVISIONS.items():
        raw=sp.check_output(["git","show",rev+":windows/src/dory.cpp"],cwd=ROOT)
        patched=instrument(raw.decode("utf-8"))
        assert "start_chat(prompt)" in patched and "save_chunk(T, left)" in patched
        data=sp.check_output(["git","show",rev+":windows/src/guesser.bin"],cwd=ROOT)
        assert hashlib.sha256(data).hexdigest()==stage.WEIGHTS[BUNDLED[engine]][1]


def local():
    old=stage.WEIGHTS.copy()
    origin,source=stage.LAB,stage.SOURCE
    with tempfile.TemporaryDirectory(dir=LAB) as scratch:
        try:
            # Simulate a machine with Git objects and no saved training exports.
            stage.LAB=stage.SOURCE=Path(scratch)
            for k in ("M","R"):
                stage.WEIGHTS[k]=(Path(scratch)/f"{k}.bin",old[k][1])
                f,expected=stage.resolve_weights(k)
                assert stage.digest(f)==expected==old[k][1]
        finally:
            stage.LAB,stage.SOURCE=origin,source
            stage.WEIGHTS.update(old)
    result={}
    for k in ("R","D4"):
        original=verify("cuda064",False,k)
        cache=verify("cuda064",True,k)
        summary=LAB/f"cache/review-edge-cuda064-{k}.json"
        result[k]=dict(original=stage.digest(original),cache=stage.digest(cache),
                       weights=old[k][1],checks=json.loads(summary.read_text()))
    return result


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    group.add_argument("--local",action="store_true")
    group.add_argument("--record",action="store_true")
    a=p.parse_args()
    sources()
    file=HERE/"064-checks.json"
    if a.record:
        records=local()
    else:
        records=json.loads(file.read_text())
        if a.local:
            assert records==local()
    assert records["R"]["original"]==records["D4"]["original"]
    assert records["R"]["cache"]==records["D4"]["cache"]
    for key in ("R","D4"):
        r=records[key]
        assert r["weights"]==stage.WEIGHTS[key][1] and r["original"]!=r["cache"]
        c=r["checks"]
        assert c["weights"]==key and c["target"]=="cuda064"
        assert (c["requests"],c["tokens"],c["reused"],c["mismatches"])==(56,664,48896,0)
        assert c["peak_bytes"]==832634880
    if a.record:
        with file.open("x") as f:
            json.dump(records,f,indent=2)
            f.write("\n")
    print("Pinned sources and 064 boundary checks passed, 112 requests and 1,328 output IDs.")


if __name__=="__main__":
    main()
