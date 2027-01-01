"""soup.py NAME RUN[*WEIGHT]... : averages the weights of drafters that were tuned from the same start (model soups, Wortsman and others, 2022,
arXiv 2203.05482), then tests the average without training. The engine's work stays the same."""
import sys, json, subprocess, pathlib, numpy as np, pipeline as P
A=P.A; V2=P.B/"trainer-v2/arena/runs"
def path(n): return next(d/f"{n}.net" for d in (A/"runs",V2,P.B/"train/arena/runs") if (d/f"{n}.net").exists())
def main(name,parts,test=True):
    total=None; weight=0
    for p in parts:
        n,_,w=p.partition("*"); w=float(w or 1); b=np.fromfile(path(n),"<f4"); head=b[:4].copy().view("<i4")
        if total is None: first=head; total=np.zeros(len(b),"f8")
        assert (head==first).all() and len(b)==len(total),(n,head,first); total+=w*b; weight+=w
    out=(total/weight).astype("<f4"); out[:4]=first.view("<f4"); out.tofile(A/f"runs/{name}_start.net")
    e=dict(name=name,sets="old,big0,big1",ahead=7,init=(P.B/"train/arena/all512").as_posix(),options=dict(layers=2,steps=0,rate=.0005,every=500,seed=1,policy=1)); e["options"]["from"]=(A/f"runs/{name}_start").as_posix()
    P.build([e])
    with open(A/f"runs/{name}.log","w") as log: subprocess.run(P.command(e),stdout=log,stderr=subprocess.STDOUT,check=True)
    json.dump({**e,"parts":parts},open(A/f"runs/{name}.finished","w"))
if __name__=="__main__": main(sys.argv[1],sys.argv[2:])
