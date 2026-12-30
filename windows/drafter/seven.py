"""seven.py train : teaches the best networks to guess seven words instead of three, for 4,000 more steps from their finished weights
seven.py score : what that brings, if a pass over five to eight words costs 1.51 plain passes
A study, not a try in the climb: only the vector of each place in a block is new, and it starts as a copy of the third."""
import sys, json, subprocess, numpy as np, pipeline as P, climb as C, long_blocks as L
RUNS={"seven_ours":("longer",None),"seven_dspark":("dspark_deep","dspark_deep"),"seven_all":("all_data","all_data")}; D,IN,HIDDEN=512,9216,2048
def widen(src,dst):
    b=np.fromfile(C.A/f"runs/{src}.net",dtype=np.float32); words,padded=b[:4].view(np.int32)[1:3]
    at=4+int(words)+D*IN+2*int(padded)*D+D*D+2*HIDDEN*D+4*D*D+3*D; assert abs(b[at-3*D:at]).max()<9          # after V, E, U, A, C, D, Q, K, X, O and the three places
    np.r_[b[:at],np.tile(b[at-D:at],4),b[at:]].astype(np.float32).tofile(C.A/f"runs/{dst}_start.net")
def entry(name):
    src,change=RUNS[name]; c={k:v for k,v in json.load(open(C.CHAMPION)).items() if k!="run"}; q={e["name"]:e for e in json.load(open(C.A/"queue.json"))}
    c=json.loads(json.dumps(c)); c["options"].update(layers=2,steps=12000)
    if change: c=C.with_change(c,q[change]["change"])
    c["ahead"]=7; c["options"].update(steps=4000,rate=5e-4); c["options"]["from"]=(C.A/f"runs/{name}_start").as_posix(); return {"name":name,**c}
if __name__=="__main__" and sys.argv[1]=="train":
    for name in sys.argv[2:] or list(RUNS)[:2]:
        widen(RUNS[name][0],name); e=entry(name); P.build([e])
        with open(C.A/f"runs/{name}.log","w") as log: subprocess.run(P.command(e),stdout=log,stderr=subprocess.STDOUT)
        print(name,"done" if P.final(name) else open(C.A/f"runs/{name}.log").read()[-300:],flush=True)
if __name__=="__main__" and sys.argv[1]=="score":
    for half in ("odds","odds2"):
        base=L.run("longer",half,1.51,.0308,0,only=3)[0]; print(half,"ours before, up to three words: %.3f"%base)
        for name,time,each in (("seven_ours",.0308,.0097),("seven_dspark",.0305,0),("seven_all",.0308,.0097)):
            if P.final(name):
                for most in (3,7): b=L.run(name,half,1.51,time,each,only=most); print("  %-13s up to %d: %.3f (%+.1f%%), %.3f words per pass, long blocks in %.0f%% of passes"%(name,most,b[0],100*(b[0]/base-1),b[1],100*b[2]))
