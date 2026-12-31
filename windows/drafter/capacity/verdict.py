"""verdict.py NAME... : estimated tokens per second of trainings from big.py against today's drafter (seven_all) and third_epoch, with the engine's measured
times (windows/drafter/coupled/p055.json). LAYER_MS is what a third layer adds to three guesses; four more guesses cost 4/3 of it."""
import sys, json, pathlib, numpy as np
R=next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir()); sys.path[:0]=[str(R/"windows/drafter/coupled"),str(R/"windows/drafter"),str(R/"windows/bench")]
import score as S
LAYER_MS=.055; H=R/"build/attention/arena/runs"; T=R/"build/trainer-v2/arena/runs"
def one(p,layers=2):
    q=json.loads(json.dumps(S.PROFILE)); x=LAYER_MS*(layers-2); q["draft3_ms"]+=x; q["extend4_ms"]+=x*4/3; return S.simulate(p,{},q)
if __name__=="__main__":
    C=S.C; base=None; print("%-18s %8s %7s %7s %7s   tokens per second by kind (own, invented, real people)"%("","tok/s","gain","words","wide"))
    for n in ["deployed_1","third_epoch_1"]+sys.argv[1:]:
        p=T/n if (T/f"{n}.policy").exists() else H/n; f=H/f"{n}.finished"; L=json.load(open(f))["options"]["layers"] if f.exists() else 2
        r=one(p,L); v=1000*C.mean(r); base=base or v
        print("%-18s %8.1f %+6.2f%% %7.3f %6.1f%%  "%(n,v,100*(v/base-1),C.mean(r,1,3),100*C.mean(r,6,3)),[round(1000*C.mean(r[r[:,0]==k]),1) for k in (1,2,3)])
