"""rounds_of_diffusion.py NAME... : tests a trained diffusion drafter with other numbers of rounds, and other limits for when a word counts as sure"""
import sys, json, subprocess, climb as C, pipeline as P
q={e["name"]:e for e in json.load(open(C.A/"queue.json"))}; base={k:v for k,v in json.load(open(C.CHAMPION)).items() if k!="run"}
for name in sys.argv[1:]:
    c=C.with_change(base,q[name]["change"]); tests=[(1,.5,0),(2,.3,0),(2,.6,0),(2,.9,0),(3,.3,0),(3,.6,0),(3,.6,1)]
    for looks,enough,in_order in tests:
        out=f"{name}_rounds{looks}_"+("in_order" if in_order else str(int(100*enough))); e=C.with_change(c,{"options":{"looks":looks,"enough":enough,**({"in_order":1} if in_order else {})}}); t={"name":out,"program":"rounds",**C.with_change(e,{"options":{"from":str(C.A/f"runs/{name}"),"steps":0}})}
        if not P.final(out): subprocess.run(P.command(t),stdout=open(C.A/f"runs/{out}.log","w"),stderr=subprocess.STDOUT)
        r=C.result(out,e); print(f"{name}: {looks} rounds, {"from left to right" if in_order else f"sure from {enough:.1f}"}: score {r['score']:.3f}, {r['words']:.3f} words per pass, drafting {100*r['drafting']:.2f}% of a pass, kept {r['kept']:.3f}",flush=True)
