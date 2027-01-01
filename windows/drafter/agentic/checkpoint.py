"""Extend the live shortlist within its padding, or export a completed network with fixed calibration."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess as sp
import sys
import numpy as np
from lab import ROOT, LAB, ARENA, BASE, BUILD, INIT, RUNS, digest
from stage import stage, check_asm

EXTRA = np.arange(14, 18, dtype="<i4")
EXTENDED = LAB / "with_markers"
WIDTH, PAD, SIZE = 512, 18176, 18072
V = WIDTH * 9216


def extend():
    sys.path.insert(0, str(ROOT / "tools"))
    from reference import W
    init = np.memmap(INIT, "<i4", "r")
    net = np.memmap(BASE.with_suffix(".net"), "<i4", "r")
    assert init[:2].tolist() == [SIZE, PAD] and net[:4].tolist() == [WIDTH, SIZE, PAD, 1]
    ids = init[2:2 + SIZE]
    np.testing.assert_array_equal(ids, net[4:4 + SIZE])
    assert not np.isin(EXTRA, ids).any() and ids[:4].tolist() == [10, 11, 12, 13]
    new_ids = np.concatenate([ids, EXTRA])
    head = W("lm_head.weight")
    scales = np.fromfile(BUILD / "batch/data.scale", "<f4")[:3072] * 16
    for kind, src, header, skip in [
            ("init", init[2+SIZE:], [SIZE+4, PAD], 0),
            ("net", net[4+SIZE:], [WIDTH, SIZE+4, PAD, 1], V)]:
        payload = src.view("<f4").copy()
        before = payload.copy()
        for part in range(2):
            off = skip + part * PAD * WIDTH
            values = payload[off:off + PAD * WIDTH].reshape(PAD, WIDTH)
            # Use the matching opening/closing thought and role delimiters as small initial vectors.
            values[SIZE:SIZE+4] = 0.5 * values[[2, 3, 0, 1]]
            np.testing.assert_array_equal(values[:SIZE].ravel(), before[off:off + SIZE * WIDTH])
            before[off+SIZE*WIDTH:off+(SIZE+4)*WIDTH] = values[SIZE:SIZE+4].ravel()
        if kind == "init":
            teacher = payload[2*PAD*WIDTH:].reshape(PAD, 3072)
            np.testing.assert_array_equal(teacher[:SIZE], head[ids] * scales)
            teacher[SIZE:SIZE+4] = head[EXTRA] * scales
            before[2*PAD*WIDTH:].reshape(PAD, 3072)[SIZE:SIZE+4] = teacher[SIZE:SIZE+4]
        np.testing.assert_array_equal(payload, before)
        dest = EXTENDED.with_suffix("." + kind)
        with dest.open("xb") as out:
            np.array(header, dtype="<i4").tofile(out)
            new_ids.tofile(out)
            payload.tofile(out)
        result = np.memmap(dest, "<i4", "r")
        assert len(result) == len(src) + len(header) + SIZE + 4
        np.testing.assert_array_equal(result[len(header):len(header) + SIZE + 4], new_ids)
        np.testing.assert_array_equal(result[len(header)+SIZE+4:].view("<f4"), payload)
        print(dest.name, len(new_ids), digest(dest))


def exporter():
    file = Path(__file__).resolve().parents[1] / "capacity/export7.py"
    frozen = sp.check_output(["git", "show", "0c87b2b:windows/drafter/capacity/export7.py"], cwd=ROOT)
    assert file.read_bytes().replace(b"\r\n", b"\n") == frozen.replace(b"\r\n", b"\n")
    spec = importlib.util.spec_from_file_location("export7", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SCALE = BUILD / "batch/data.scale"
    return module.export


def export(name, steps=10000):
    old = name == "R"
    src = BASE if old else RUNS / name
    report = [json.loads(s) for s in src.with_suffix(".jsonl").read_text().splitlines()]
    assert report[-1]["what"] == "held"
    assert not src.with_suffix(".report").exists() or old
    if not old:
        assert max(r["step"] for r in report) == steps
    out = RUNS / (name + ".bin")
    assert not out.exists()
    net = src.with_suffix(".net")
    exporter()(net, src.with_suffix(".odds"), out)
    if old:
        assert digest(out) == digest(ARENA / "again2.bin")
    meta = np.fromfile(out, "<i4", count=5)
    assert meta.tolist() == [WIDTH, meta[1], 2048, 2, 0]
    ids = np.fromfile(out, "<i4", meta[1], offset=664)
    assert len(set(ids)) == meta[1] and meta[1] in [SIZE, SIZE + 4]
    np.testing.assert_array_equal(ids, np.fromfile(net, "<i4", len(ids), offset=16))
    if len(ids) > SIZE:
        np.testing.assert_array_equal(ids[-4:], EXTRA)
    bins = np.fromfile(out, "<f4", 161, offset=20)
    assert np.isfinite(bins).all() and np.all((bins >= 0) & (bins <= 1))
    assert (np.diff(bins[:77].reshape(7, 11), axis=1) >= 0).all()
    assert (np.diff(bins[77:].reshape(7, 12), axis=1) >= 0).all()
    record = dict(name=name, net=digest(net), engine_weights=digest(out), vocabulary=len(ids),
                  seconds=max(r["seconds"] for r in report), steps=max(r["step"] for r in report))
    print(json.dumps(record))
    if not old:
        for engine in ("trace", "cuda", "asm"):
            stage(engine, name)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=10000)
    args = p.parse_args()
    if args.name == "markers":
        extend()
    else:
        export(args.name, args.steps)
