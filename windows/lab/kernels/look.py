"""look.py A B: raw scores of two engines on the same texts, and the widest pass of each. Development texts only."""
import sys, json, subprocess, pathlib, os, tempfile, numpy as np
H=pathlib.Path(__file__).parent; R=H.parents[1]; MODEL=str(R/"models/Dory2.0-4B-NVFP4"); V=131072
words=sum(json.loads((R/"build/fresh.json").read_text()),[])*8
cases=[(words[o:o+p+t],list(range(p,p+t))) for o in (0,233) for p in (256,768) for t in (4,5,6,7,8)]+[(words[:n],[0,n//2,n-1]) for n in (5,8,64,300)]
def ask(name,requests,env={}):
    p=subprocess.run([str(H/name/"windows/build/dory.exe"),"--model",MODEL,"--loops","2","--ctx","4096"],input="".join(json.dumps(r)+"\n" for r in requests),text=True,capture_output=True,env={**os.environ,**env},timeout=300)
    if p.returncode: sys.exit(name+": "+p.stderr[-800:])
    return p
def scores(name):
    out=[]; t=pathlib.Path(tempfile.mkdtemp(dir=H)); ask(name,[dict(op="logits",prompt=a,positions=b,out=str(t/f"{k}.f32")) for k,(a,b) in enumerate(cases)])
    for k,(a,b) in enumerate(cases): out.append(np.fromfile(t/f"{k}.f32","<f4").reshape(len(b),V)); (t/f"{k}.f32").unlink()
    t.rmdir(); return out
a,b=(scores(n) for n in sys.argv[1:3]); worst=0; kl=0; n=0; flips=0
for x,y in zip(a,b):
    assert np.isfinite(y).all(); worst=max(worst,float(abs(x-y).max())); flips+=int((x.argmax(1)!=y.argmax(1)).sum()); n+=len(x)
    for p,q in zip(x.astype(float),y.astype(float)): p=p-p.max(); q=q-q.max(); p-=np.log(np.exp(p).sum()); q-=np.log(np.exp(q).sum()); kl+=float((np.exp(p)*(p-q)).sum())
print(f"{n} positions: largest difference of a score {worst:.2e}, mean KL {kl/n:.2e}, {flips} best words differ")
