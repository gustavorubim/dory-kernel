"""versus.py TREE_A TREE_B [QUESTIONS] : two engines on the same questions. Words of one pass arrive together, so the pauses show the passes.
Prints words per second, words per pass and time per pass, and whether the texts are the same.
TREE_A can also be llama.cpp."""
import sys, json, time, pathlib, numpy as np
R=str(next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir())); sys.path.insert(0,R+"/windows/bench"); import run
W=run.prompts()["warmup"]; fresh=json.load(open(R+"/build/fresh.json")); most=int(sys.argv[3]) if len(sys.argv)>3 else 40
raw=np.fromfile(R+"/build/real/exam.bin","<i4"); exam=[]; at=0
while at<len(raw) and len(exam)<440: n=int(raw[at]); exam.append(raw[at+1:at+1+n].tolist()); at+=1+n
kinds={"invented":fresh,"real people":exam[::max(1,len(exam)//most)][:most]}; got={}
for tree in sys.argv[1:3]:
    e=run.LlamaCpp() if tree=="llama.cpp" else run.Engine(tree); e.generate(W,16)
    for kind,P in kinds.items():
        words=passes=0; took=0; texts=[]
        for ids in P:
            toks,_,t=e.generate(ids,96); gaps=np.diff(t); words+=len(toks)-1; passes+=int((gaps>.0015).sum()); took+=t[-1]-t[0]; texts.append(toks)
        got[tree,kind]=(words/took,words/passes,1e3*took/passes,texts)
    e.close()
a,b=sys.argv[1:3]
for kind,P in kinds.items():
    x,y=got[a,kind],got[b,kind]; same=sum(p==q for p,q in zip(x[3],y[3]))
    for n,g in ((a,x),(b,y)): print(f"{kind:12} {n[-22:]:22} {g[0]:6.1f} words/s, {g[1]:.3f} words per pass, {g[2]:.3f} ms per pass")
    print(f"{'':12} {100*(y[0]/x[0]-1):+.1f}% speed, {same} of {len(P)} texts the same")
