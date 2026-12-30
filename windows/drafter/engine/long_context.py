"""long_context.py [TREE] : how fast the engine and llama.cpp write after texts of 250 to 8,000 words. The texts are questions and answers from the exam,
one after the other. Two texts per length, 96 words each. Words of one pass arrive together, so the pauses show the passes."""
import sys, json, pathlib, numpy as np
R=next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir()); sys.path.insert(0,str(R/"windows/bench")); import run
run.CFG["ctx"]=8192; f=run.CFG["baseline"]["flags"]; f[f.index("--ctx-size")+1]="8192"
raw=np.fromfile(R/"build/real/exam.tokens","<i4"); words=[]; at=0
while at+2<len(raw): n=int(raw[at]); words+=raw[at+2:at+2+n].tolist(); at+=2+n          # each text: its length, the length of its question, its words
LENGTHS=(250,1000,2000,4000,8000); warm=run.prompts()["warmup"]; out={}
for name,make in (("ours",lambda:run.Engine(sys.argv[1] if len(sys.argv)>1 else str(R))),("llama.cpp",run.LlamaCpp)):
    e=make(); e.generate(warm,8); e.generate(warm,8)
    for n in LENGTHS:
        speed=[]; read=[]; ms=[]; per=[]
        for start in (0,40000):
            toks,t0,t=e.generate(words[start:start+n],96); gaps=np.diff(t); passes=int((gaps>.0015).sum()); speed.append((len(toks)-1)/(t[-1]-t[0])); read.append(n/(t[0]-t0)); ms.append(1e3*(t[-1]-t[0])/passes); per.append((len(toks)-1)/passes)
        out.setdefault(name,{})[n]=[float(np.mean(x)) for x in (speed,read,ms,per)]; print(f"{name:10} {n:5} words: writes {np.mean(speed):6.1f} words/s, reads {np.mean(read):7.1f}, {np.mean(ms):6.3f} ms per pass, {np.mean(per):.2f} words per pass",flush=True)
    e.close()
json.dump(out,open(R/"build/long_context.json","w"),indent=1)
