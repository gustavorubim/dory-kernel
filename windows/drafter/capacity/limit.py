"""limit.py NAME... : estimated tokens per second for other limits on the product of the first three chances, above which the drafter guesses four more. Chosen on the texts for decisions (.policy), then checked on the others (.report)."""
import sys, re, json, inspect, pathlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
R=next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir()); sys.path[:0]=[str(R/"windows/drafter/coupled"),str(R/"windows/drafter"),str(R/"windows/bench")]
import score as S
H=R/"build/attention/arena/runs"; T=R/"build/trainer-v2/arena/runs"; LIMITS=[.35,.4,.45,.5,.55,.6,.65,.7,.8]; source=inspect.getsource(S.choose); assert source.count("np.float32(.55)")==1
def one(a):
    name,limit,rep=a; exec(source.replace("np.float32(.55)",f"np.float32({limit})"),S.__dict__); p=T/name if (T/f"{name}.policy").exists() else H/name
    return 1000*S.C.mean(S.simulate(p,{},S.PROFILE,rep))
if __name__=="__main__":
    names=sys.argv[1:]; jobs=[(n,l,r) for n in names for r in (False,True) if (T/f"{n}.report").exists() or (H/f"{n}.report").exists() or not r for l in LIMITS]
    with ProcessPoolExecutor(12) as pool: v=dict(zip(jobs,pool.map(one,jobs)))
    print(" "*24+"".join(f"{l:7}" for l in LIMITS))
    for n in names:
        for r in (False,True):
            if (n,.55,r) in v: print(f"{n:14}{'check' if r else 'decide':10}"+"".join(f"{v[n,l,r]:7.1f}" for l in LIMITS))
