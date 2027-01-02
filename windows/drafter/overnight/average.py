"""Recalibrate fixed equal means of compatible full-precision drafters."""
import argparse
import json
import numpy as np
from common import NIGHT, HERE, RUNS, digest
from lab import INIT, train
from play import cool
from checkpoint import EXTENDED, export
from untied import BUILDER, checkpoint
from replay_policy import run

PARENTS = {"H4": ("D4","D5","F4"), "H5": ("E4","E5")}


def mean(files, out):
    expected = None
    for file in files:
        ids = checkpoint(file,False)[0]
        header = file.read_bytes()[:16+4*len(ids)]
        if expected is None:
            expected = header
            total = np.zeros((file.stat().st_size-len(header))//4, dtype="<f8")
        if header != expected:
            raise ValueError("Different model layouts or vocabulary order")
        floats = np.memmap(file,"<f4","r",offset=len(header))
        assert floats.shape == total.shape and np.isfinite(floats).all()
        total += floats
    avg = (total/len(files)).astype("<f4")
    assert np.isfinite(avg).all()
    if not out.exists():
        with out.open("xb") as f:
            f.write(expected)
            avg.tofile(f)
    assert out.read_bytes() == expected+avg.tobytes()
    np.testing.assert_array_equal(checkpoint(out,False)[0],ids)


def test():
    d = RUNS/"D4.net"
    out = NIGHT/"identical.net"
    mean([d,d,d],out)
    assert digest(d) == digest(out)
    try:
        mean([d,RUNS/"E4.net"],NIGHT/"incompatible.net")
    except ValueError as e:
        assert "vocabulary" in str(e)
    else:
        raise AssertionError("Mixed shortlist should fail")
    print("Identical inputs reproduced. Different shortlist refused.",flush=True)


def evaluate(name):
    parents = PARENTS[name]
    inputs = [(RUNS/n).with_suffix(".net") for n in parents]
    base = NIGHT/("mean-"+name)
    mean(inputs,base.with_suffix(".net"))
    init = EXTENDED.with_suffix(".init") if name=="H4" else INIT
    out = RUNS/name
    if not out.with_suffix(".odds").exists():
        cool()
        train(name[0],int(name[1]),[NIGHT/"new"],base,init,variant=BUILDER,steps=0)
    assert digest(base.with_suffix(".net")) == digest(out.with_suffix(".net"))
    assert not out.with_suffix(".report").exists()
    if not out.with_suffix(".bin").exists():
        export(name,steps=0)
    calibration, points = run(name)
    reference, start = run("again2")
    np.testing.assert_array_equal(points,start)
    old = []
    for parent in parents:
        prev, same = run(parent)
        np.testing.assert_array_equal(points,same)
        old.append(prev["estimated_tps"])
    row = dict(name=name, parents=dict(zip(parents,old)),inputs=[digest(f) for f in inputs],
               net=digest(out.with_suffix(".net")),exported=digest(out.with_suffix(".bin")),
               bytes=out.with_suffix(".bin").stat().st_size,calibration=calibration,steps=0,
               vs_R=calibration["estimated_tps"]/reference["estimated_tps"]-1,
               vs_mean=calibration["estimated_tps"]/np.mean(old)-1)
    with (HERE/(name+".json")).open("x") as f:
        json.dump(row,f,indent=2)
        f.write("\n")
    print(name,calibration["tpp"],calibration["estimated_tps"],row["vs_R"],row["vs_mean"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name",choices=["test",*PARENTS])
    args = p.parse_args()
    if args.name=="test":
        test()
    else:
        evaluate(args.name)
