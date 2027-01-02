"""Start distance-specific training at exactly the ordinary seven-guess network.

The legacy engine's head[4] selects separate A, Q, O, C and D matrices.
The K and X tables, vocabulary and readout remain shared.
"""
import argparse
import json
import shutil
import numpy as np
from common import ROOT, HERE, NIGHT, RUNS, LAB, BUILD, digest
from lab import BASE, ARENA, trainer
from stage import replace, stage

D, H, L, G = 512, 2048, 2, 7
EXPANDED = NIGHT / "independent"
SHAPES = {"C":(H,D),"D":(D,H),"Q":(D,D),"O":(D,D),"K":(D,D),"X":(D,D)}
BUILDER = "schedule-trainer"


def match_shuffle(src):
    # The initial extra random weights get replaced on --from. Do not let
    # their number affect the shuffle or any later random numbers.
    mark="    for (int i = 1; untied && i < WORDS; i++) {"
    src=replace(src,mark,"    const auto shuffle_state = dice;\n"+mark)
    mark='    const bool among = number("--among", 0) && block, all_unknown = number("--unknown", 0);'
    return replace(src,mark,"    dice = shuffle_state;\n"+mark)


def checkpoint(path,independent):
    header=np.fromfile(path,"<i4",4)
    d,n,pad,attention=map(int,header)
    assert (d,pad,attention)==(D,18176,1) and 18072<=n<=pad
    ids=np.fromfile(path,"<i4",n,offset=16)
    assert len(set(ids))==n and ids.min()>=0 and ids.max()<131072
    data=np.memmap(path,"<f4",mode="r",offset=16+4*n)
    pos=0
    def take(r,c):
        nonlocal pos
        view=data[pos:pos+r*c].reshape(r,c)
        pos+=r*c
        assert np.isfinite(view).all()
        return view
    base=[take(D,9216),take(pad,D)[:n],take(pad,D)[:n]]
    a=[take(D,D)]
    layers=[]
    for l in range(L):
        layers.append({k:take(*SHAPES[k]) for k in "CDQKXO"})
        if not l:
            take(G,D)
    blocks=[layers]
    if independent:
        for i in range(1,G):
            if i>1:
                a.append(take(D,D))
            blocks.append([{k:take(*SHAPES[k]) for k in "CDQO"} for _ in range(L)])
    assert pos==len(data), (pos,len(data))
    return ids,base,a,blocks


def expand(source,dest):
    ids,base,a,blocks=checkpoint(source,False)
    with source.open("rb") as f, dest.open("xb") as out:
        shutil.copyfileobj(f,out)
        for i in range(1,G):
            if i>1:
                a[0].tofile(out)
            for layer in blocks[0]:
                for k in "CDQO":
                    layer[k].tofile(out)
    newids,newbase,steps,parts=checkpoint(dest,True)
    assert np.array_equal(ids,newids) and all(np.array_equal(x,y) for x,y in zip(base,newbase,strict=True))
    assert all(np.array_equal(a[0],v) for v in steps)
    for xs in parts:
        for x,y in zip(blocks[0],xs,strict=True):
            for k in y:
                assert np.array_equal(x[k],y[k])


def calibration(odds):
    rows=np.fromfile(odds,"<f4").reshape(-1,3)
    cuts,table=[],[]
    for i in range(G):
        x,correct=rows[rows[:,0]==i][:,1:].T
        assert len(x) and np.isfinite(x).all()
        edges=np.quantile(x,np.linspace(0,1,13)[1:-1])
        band=np.searchsorted(edges,x,side="right")
        cuts.append(edges)
        table.append(np.maximum.accumulate([(correct[band==j].sum()+1)/((band==j).sum()+3) for j in range(12)]))
    return np.array(cuts,"<f4").tobytes()+np.array(table,"<f4").tobytes()


def pack(m,columns=False):
    # Use the same row and optional column scales as capacity/export7.py.
    col=np.abs(m).max(0)+1e-12 if columns else np.ones(m.shape[1],"f4")
    row=np.abs(m/col).max(1)/127+1e-12
    q=np.round(m/col/row[:,None])
    assert np.isfinite(row).all() and np.abs(q).max()<=127
    return row.astype("<f4").tobytes()+(col.astype("<f4").tobytes() if columns else b"")+q.astype("i1").tobytes()


def render(net,odds,independent):
    ids,(v,e,u),steps,blocks=checkpoint(net,independent)
    scale=np.fromfile(BUILD/"batch/data.scale","<f4")
    assert len(scale)==9216 and (scale>0).all()
    yield np.array([D,len(ids),H,L,int(independent)],"<i4").tobytes()
    yield calibration(odds)
    yield ids.tobytes()
    yield pack(v/(16*scale),True)
    yield pack(e)
    yield pack(u)
    for a in steps:
        yield pack(a)
    for block in blocks:
        for layer in block:
            for k in "QOCD":
                yield pack(layer[k].T if k=="D" else layer[k])
    for layer in blocks[0]:
        yield pack(layer["K"])
        yield pack(layer["X"])


def initial():
    src,odds=BASE.with_suffix(".net"),BASE.with_suffix(".odds")
    dest=EXPANDED.with_suffix(".net")
    if not dest.exists():
        expand(src,dest)
    old=list(render(src,odds,False))
    assert b"".join(old)==(ARENA/"again2.bin").read_bytes()
    chunks=list(render(dest,odds,True))
    assert chunks[0]==old[0][:-4]+b"\x01\0\0\0"
    assert chunks[1:6]==old[1:6]
    assert chunks[6:12]==old[6:7]*6
    assert chunks[12:68]==old[7:15]*7
    assert chunks[68:]==old[15:]
    out=RUNS/"U0.bin"
    if not out.exists():
        with out.open("xb") as f:
            f.writelines(chunks)
    assert out.read_bytes()==b"".join(chunks)
    print("Initial matrices match",out.stat().st_size,digest(out),flush=True)


def export(name):
    base=RUNS/name
    report=[json.loads(line) for line in base.with_suffix(".jsonl").read_text().splitlines()]
    assert report[-1]["what"]=="held" and not base.with_suffix(".report").exists()
    assert max(r["step"] for r in report)==10000
    with base.with_suffix(".bin").open("xb") as out:
        out.writelines(render(base.with_suffix(".net"),base.with_suffix(".odds"),True))
    print("Exported",name,digest(base.with_suffix(".bin")),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["init","build","export","stage"])
    parser.add_argument("name",nargs="?")
    a=parser.parse_args()
    if a.action=="init":
        initial()
    elif a.action=="build":
        trainer(BUILDER,match_shuffle)
    elif a.action=="stage":
        for engine in ("trace","cuda","asm"):
            stage(engine,a.name)
    else:
        export(a.name)
