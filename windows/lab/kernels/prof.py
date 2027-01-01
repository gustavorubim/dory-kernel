"""prof.py N NAMES...: kcycles per pass and per kind of operation, from the engine's own profile. A few texts, 128 words each."""
import sys, re, json, subprocess, pathlib, os, collections
H=pathlib.Path(__file__).parent; R=H.parents[1]; MODEL=str(R/"models/Dory2.0-4B-NVFP4"); T=sys.argv[1]
words=sum(json.loads((R/"build/fresh.json").read_text()),[])*8; seen={}
for name in sys.argv[2:]:
    q=[dict(op="generate",prompt=words[k*200:k*200+128],n=160) for k in range(4)]
    p=subprocess.run([str(H/name/"windows/build/dory.exe"),"--model",MODEL,"--loops","2","--ctx","4096"],input="".join(json.dumps(r)+"\n" for r in q),text=True,capture_output=True,env={**os.environ,"DORY_PROFILE":"1"},timeout=300); assert p.returncode==0,p.stderr[-500:]
    kinds=collections.Counter(); on=False
    for l in p.stderr.splitlines():
        m=re.match(r"(\d+) passes of (\d+) kcycles for (\d+) tokens",l)
        if m:
            on=m[3]==T
            if on: head=f"{m[1]} passes of {m[2]} kcycles"
            continue
        m=re.match(r"\s*[\d.]+%\s+(\d+) kcycles\s+(\d+) x\s+\d+ cycles\s+(.*)",l)
        if on and m:
            k=m[3]; k="grouped matrices" if " + " in k and "x3072" in k else k; kinds[k]+=int(m[1])
    seen[name]=(head,kinds)
names=sys.argv[2:]
print("for",T,"tokens:"); [print(f"  {n}: {seen[n][0]}") for n in names]
for k,_ in seen[names[0]][1].most_common(26): print(f"{k:24}"+"".join(f"{seen[n][1][k]:9}" for n in names))
