"""profp.py NAME LENGTH... : the engine's own profile of reading prompts of these lengths, in kcycles per kind of operation"""
import sys, re, json, subprocess, pathlib, os, collections
H=pathlib.Path(__file__).parent; R=H.parents[1]; words=sum(json.loads((R/"build/fresh.json").read_text()),[])*8; name=sys.argv[1]; Ls=[int(x) for x in sys.argv[2:]]
q=[dict(op="generate",prompt=words[k*200:k*200+n],n=2) for k,n in enumerate(Ls)]
p=subprocess.run([str(H/name/"windows/build/dory.exe"),"--model",str(R/"models/Dory2.0-4B-NVFP4"),"--loops","2","--ctx","4096"],input="".join(json.dumps(r)+"\n" for r in q),text=True,capture_output=True,env={**os.environ,"DORY_PROFILE":"1"},timeout=100); assert p.returncode==0,p.stderr[-500:]
got={}; cur=None
for l in p.stderr.splitlines():
    if m:=re.match(r"(\d+) passes of (\d+) kcycles for (\d+) tokens",l): cur=int(m[3]); got.setdefault(cur,[int(m[2]),collections.OrderedDict()]); continue
    if cur and (m:=re.match(r"\s*([\d.]+)%\s+(\d+) kcycles\s+(\d+) x\s+(\d+) cycles\s+(.*)",l)): got[cur][1].setdefault(m[5],(int(m[2]),int(m[3])))
ks=[n for n in Ls if n in got]; print(f"{'':34}"+"".join(f"{n:9}" for n in ks)); print(f"{'whole pass':34}"+"".join(f"{got[n][0]:9}" for n in ks))
for k in list(got[ks[0]][1])[:24]: print(f"{k[:34]:34}"+"".join(f"{got[n][1].get(k,(0,0))[0]:9}" for n in ks)+f"  x{got[ks[0]][1][k][1]}")
if not ks: print(p.stderr[-1500:])
