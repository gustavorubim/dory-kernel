"""prices.py NAME... : the same for other prices of wider passes: all prices times a factor, and the prices of 4+ guesses alone."""
import sys, pathlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
from limit import S,H,T
P0=np.array(S.PRICE,'f'); F=[.6,.7,.8,.9,1,1.1,1.2,1.35,1.5]
def one(a):
    n,f,wide=a; P=P0.copy(); P[3 if wide else 0:]*=f; S.PRICE=np.maximum.accumulate(P); p=T/n if (T/f"{n}.policy").exists() else H/n
    return 1000*S.C.mean(S.simulate(p,{},S.PROFILE))
if __name__=="__main__":
    print("today",P0); jobs=[(n,f,w) for n in sys.argv[1:] for w in (0,1) for f in F]
    with ProcessPoolExecutor(12) as pool: v=dict(zip(jobs,pool.map(one,jobs)))
    print(" "*24+"".join(f"{f:7}" for f in F)); [print(f"{n:14}{'4+ only' if w else 'all':10}"+"".join(f"{v[n,f,w]:7.1f}" for f in F)) for n in sys.argv[1:] for w in (0,1)]
