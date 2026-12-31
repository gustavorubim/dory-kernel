"""big.py NAME... : long trainings on all data, seven guesses, that start from a finished drafter (Net2Net, arXiv 1511.05641).
With "kvh" the keys of a group of heads start as their mean. A new layer starts with O = D = 0, so at first it passes everything on unchanged. Entries are in big.json:
{"name", "from": a run of build/train/arena, "from_layers", "sets", "ffx", "options": {"layers", "steps", "rate", ...}}"""
import sys, json, subprocess, pathlib, time, numpy as np, pipeline as P
A=P.A; OLD=P.B/"train/arena/runs"; D,IN=512,9216
def start(e):
    """Seven places instead of three, and more layers."""
    b=np.fromfile(next(d/f"{e['from']}.net" for d in (OLD,A/"runs",P.B/"trainer-v2/arena/runs") if (d/f"{e['from']}.net").exists()),dtype=np.float32); words,padded=map(int,b[:4].view(np.int32)[1:3]); H=4*D; L=e.get("from_layers",2); out=A/f"runs/{e['name']}_start.net"
    layer=2*H*D+4*D*D; at=4+words+D*IN+2*padded*D+D*D+layer; body=b[at:]; places=(len(body)-(L-1)*layer)//D; assert len(body)==places*D+(L-1)*layer and places in(3,7) and abs(body[:places*D]).max()<9
    where=body[:places*D] if places==7 else np.r_[body[:3*D],np.tile(body[2*D:3*D],4)]; parts=[b[:at],where,body[places*D:]]; rng=np.random.default_rng(1); r=lambda *s: rng.normal(0,D**-.5,s).astype("f4").ravel()
    for _ in range(L,e["options"]["layers"]): parts+=[r(H,D),np.zeros(D*H,"f4"),r(D,D),r(D,D),r(D,D),np.zeros(D*D,"f4")]        # C D Q K X O
    if k:=e.get("kvh"):         # GQA's own way to start from more keys: the mean of the heads that share one (arXiv 2305.13245)
        b=np.concatenate(parts); pool=lambda m: m.reshape(k,8//k,D//8,D).mean(1).ravel(); n=e["options"]["layers"]; cut=[]          # of a layer: C D Q K X O
        spots=[at-3*D*D]+[at+7*D+i*layer+2*H*D+D*D for i in range(n-1)]; last=0
        for s in spots: cut+=[b[last:s],pool(b[s:s+D*D]),pool(b[s+D*D:s+2*D*D])]; last=s+2*D*D
        parts=cut+[b[last:]]
    np.concatenate(parts).astype("<f4").tofile(out); return out.with_suffix("")
def config(e): return {"name":e["name"],**({"kvh":e["kvh"]} if "kvh" in e else {}),"sets":e["sets"],"init":(P.B/"train/arena/all512").as_posix(),"ahead":7,"options":{"every":500,"policy":1,"seed":1,**e["options"]}}
def main(names):
    for e in json.load(open(A/"big.json",encoding="utf-8")):
        if names and e["name"] not in names or (A/f"runs/{e['name']}.finished").exists(): continue
        c=config(e); c["options"]["from"]=start(e).as_posix(); P.build([c]); t=time.time(); print("start",e["name"],time.strftime("%H:%M"),flush=True)
        with open(A/f"runs/{e['name']}.log","w") as log: code=subprocess.run(P.command(c),stdout=log,stderr=subprocess.STDOUT).returncode
        if code: print("FAILED",e["name"],code,open(A/f"runs/{e['name']}.log").read()[-400:],flush=True); return 1
        json.dump(c,open(A/f"runs/{e['name']}.finished","w")); print("DONE",e["name"],"%.1f min"%((time.time()-t)/60),json.dumps(P.lines(e["name"])[-1]["tests"])[:400],flush=True)
if __name__=="__main__": sys.exit(main(sys.argv[1:]))
