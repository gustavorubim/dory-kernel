"""The whole way from questions to a drafter, one step at a time or all in a row. Only needs Python's standard library.

  pipeline.py collect FROM TO         the model answers part FROM to TO of the questions, 64 at a time, and we keep its hidden states
  pipeline.py words SETS LEAST NAME [WIDTH]   lists the words it uses, and the drafter's first version of their embedding
  pipeline.py race FILE [ONLY...]     trains every entry of FILE that has no result yet, one after the other
  pipeline.py table [FILE]            all results so far, best first
  pipeline.py plot OUT.html [NAMES]   words per pass during training, as a page
An entry: {"name", "about", "dim", "ahead", "ffx", "sets", "init", "options"}. Everything it makes is in runs/NAME.*"""
import sys, os, json, subprocess, pathlib, time, re, html
A=pathlib.Path(__file__).resolve().parent; R=next(p for p in A.parents if (p/"mac").is_dir()); B=R/"build"       # the texts are in build/, everything else is here
SETS={"old":B/"batch/data", "exam":B/"real/exam", **{f"big{k}":B/f"batch4/big{k}" for k in range(40)}, **{f"real{k}":B/f"real/real{k}" for k in range(9)}}
def build(entries):
    """One program per width, number of guesses and size of the hidden layer, compiled at the same time."""
    want={(e.get("dim",512),e.get("ahead",3),e.get("ffx",4),e.get("kvh",e.get("heads",8)),e.get("heads",8)) for e in entries}; jobs=[]
    source=(A/"src/train.cu").stat().st_mtime
    for d,a,f,k,h in sorted(want):
        exe=A/f"bin/train_{d}_{a}_{f}_{k}_{h}.exe"
        if exe.exists() and exe.stat().st_mtime>source: continue
        folder=A/f"bin/{d}_{a}_{f}_{k}_{h}"; folder.mkdir(exist_ok=True); (folder/"train.cu").write_bytes((A/"src/train.cu").read_bytes())
        (folder/"build.cmd").write_text(f'''@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.0\\bin;%PATH%"
call "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul 2>nul
nvcc -O3 -std=c++20 -arch=sm_89 -DDIM={d} -DAHEAD={a} -DFFX={f} -DKVH={k} -DHEADS={h} -Xcompiler "/O2 /EHsc /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS" train.cu -o ..\\train_{d}_{a}_{f}_{k}_{h}.exe
''')
        jobs.append((exe,subprocess.Popen(["cmd","/c",str(folder/"build.cmd")],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,creationflags=0x4000)))
    for exe,p in jobs:
        out=p.communicate()[0]
        if p.returncode or not exe.exists(): sys.exit(f"could not build {exe.name}:\n{out[-3000:]}")
        print("built",exe.name,flush=True)
def lines(name):
    try: return [json.loads(l) for l in open(A/f"runs/{name}.jsonl",encoding="utf-8") if l.endswith("}\n")]
    except FileNotFoundError: return []
def final(name): return next((l for l in lines(name) if l["what"]=="final"),None)
def command(e):
    exe=A/f"bin/train_{e.get('dim',512)}_{e.get('ahead',3)}_{e.get('ffx',4)}_{e.get('kvh',e.get('heads',8))}_{e.get('heads',8)}.exe"
    if "program" in e: exe=A/f"bin/{e['program']}.exe"
    c=[str(exe),"--data",",".join(("-" if s[0]=="-" else "")+SETS[s.lstrip("-")].as_posix() for s in e["sets"].split(",")),"--init",str(A/f"{e.get('init','all512')}.init"),"--out",str(A/f"runs/{e['name']}"),"--attention","1","--cosine","1","--seconds","36000"]
    if SETS["exam"].with_suffix(".tokens").exists(): c+=["--exam",SETS["exam"].as_posix()]
    o={"steps":6000,"every":500,**e.get("options",{})}
    if "muon_step" in o: o["muon_rate"]=o.pop("muon_step")/o.get("rate",1e-3)        # Muon's own step size, whatever Adam's is
    for k,v in o.items(): c+=[f"--{k}",str(v)]
    return c
def said(f,name):
    t=f["tests"]; return f"{name:22} mine {t[0]['few']:.3f}  invented {t[1]['few']:.3f}  mean {(t[0]['few']+t[1]['few'])/2:.3f} words per pass" + (f"  (longest blocks {t[0]['most']:.3f} {t[1]['most']:.3f})" if len(t[0]["right"])>3 else "")
def race(file,only):
    entries=[e for e in json.load(open(file,encoding="utf-8")) if not only or e["name"] in only]; entries=[e for e in entries if not final(e["name"])]
    build(entries)
    for e in entries:
        a=time.time()
        with open(A/f"runs/{e['name']}.log","w") as log: code=subprocess.run(command(e),stdout=log,stderr=subprocess.STDOUT).returncode
        f=final(e["name"]); took=f"  {(time.time()-a)/60:.1f} min"
        print(said(f,e["name"])+took if f else f"{e['name']}: failed with code {code}: "+open(A/f"runs/{e['name']}.log").read()[-300:],flush=True)
def names(): return sorted({p.stem for p in (A/"runs").glob("*.jsonl")})
def table(file=None):
    about={e["name"]:e["about"] for e in json.load(open(file,encoding="utf-8"))} if file else {}
    rows=[(f,n) for n in names() if (f:=final(n)) and (not about or n in about)]
    for f,n in sorted(rows,key=lambda x:-sum(t["few"] for t in x[0]["tests"])): print(said(f,n),f"{lines(n)[-3]['seconds']/60:5.1f} min ",about.get(n,""))
COLORS=[("#257de0","#338ced"),("#f47230","#e76624"),("#00b894","#00a888"),("#f2a600","#d28e05"),("#ee7fac","#e24d8b")]
def plot(out,chosen,title="Words per pass while training"):
    """The best five in colour, the others in grey, and a table with all of them."""
    runs={n:[(l["step"],sum(t["few"] for t in l["tests"])/2,l) for l in lines(n) if l["what"]=="step"] for n in (chosen or names())}; runs={n:v for n,v in runs.items() if v}
    order=sorted(runs,key=lambda n:-runs[n][-1][1]); W,H,L,T=760,380,48,16; far=max(v[-1][0] for v in runs.values()); values=[p[1] for v in runs.values() for p in v]
    lo,hi=int(min(values)*10)/10,int(max(values)*10+1)/10; X=lambda s:L+(W-L-150)*s/far; Y=lambda v:T+(H-T-30)*(hi-v)/(hi-lo); s=[]; at=[]
    k=lo
    while k<=hi+1e-9: s.append(f'<line x1="{L}" x2="{W-150}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" class="grid"/><text x="{L-8}" y="{Y(k)+4:.1f}" text-anchor="end">{k:.1f}</text>'); k+=0.1 if hi-lo<1.2 else 0.2
    for q in range(0,5): s.append(f'<text x="{X(far*q/4):.0f}" y="{H-8}" text-anchor="middle">{far*q/4:,.0f}</text>')
    for i,n in reversed(list(enumerate(order))):
        c=f"c{i}" if i<5 else "rest"; s.append(f'<polyline class="{c}" points="'+" ".join(f"{X(a):.1f},{Y(b):.1f}" for a,b,_ in runs[n])+f'"><title>{html.escape(n)}: {runs[n][-1][1]:.3f}</title></polyline>')
    for i,n in enumerate(order[:5]):
        y=Y(runs[n][-1][1])+4
        while any(abs(y-o)<15 for o in at): y+=1
        at.append(y); s.append(f'<circle cx="{X(runs[n][-1][0]):.1f}" cy="{Y(runs[n][-1][1]):.1f}" r="4" class="d{i}"/><text x="{X(runs[n][-1][0])+10:.0f}" y="{y:.1f}" class="name">{html.escape(n)}</text>')
    css="".join(f".c{i}{{stroke:var(--s{i})}}.d{i}{{fill:var(--s{i});stroke:var(--bg);stroke-width:2}}" for i in range(5))
    light=";".join(f"--s{i}:{a}" for i,(a,b) in enumerate(COLORS)); dark=";".join(f"--s{i}:{b}" for i,(a,b) in enumerate(COLORS))
    row="".join(f"<tr><td>{html.escape(n)}</td><td>{runs[n][-1][0]:,}</td>"+"".join(f"<td>{t['few']:.3f}</td>" for t in runs[n][-1][2]["tests"])+f"<td>{runs[n][-1][1]:.3f}</td><td>{runs[n][-1][2]['seconds']/60:.0f} min</td></tr>" for n in order)
    pathlib.Path(out).write_text(f'''<!doctype html><meta charset="utf-8"><title>{title}</title><style>:root{{color-scheme:light dark;--bg:#fff;--ink:#191919;--soft:#666;--grid:#e6e6e6;--rest:#c4c4c4;{light}}}@media(prefers-color-scheme:dark){{:root{{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#333;--rest:#555;{dark}}}}}
body{{font:15px system-ui;background:var(--bg);color:var(--ink);max-width:800px;margin:24px auto;padding:0 16px}}svg{{width:100%}}text{{font-size:12px;fill:var(--soft)}}text.name{{fill:var(--ink)}}.grid{{stroke:var(--grid)}}polyline{{fill:none;stroke-width:2}}.rest{{stroke:var(--rest)}}{css}td,th{{padding:4px 12px 4px 0;text-align:right;font-variant-numeric:tabular-nums}}td:first-child,th:first-child{{text-align:left}}</style>
<h2>{title}</h2><p>How many words a pass of the large model yields on texts that the drafter has never seen, if it always checks three guesses. Horizontal: training steps.</p><svg viewBox="0 0 {W} {H}">{"".join(s)}</svg>
<table><tr><th>Drafter</th><th>Steps</th><th>My questions</th><th>Invented questions</th><th>Mean</th><th>Time</th></tr>{row}</table>''',encoding="utf-8"); print("wrote",out)
def collect(a,b): subprocess.run(["C:/Program Files/Git/bin/bash.exe",str(B/"batch4/collect.sh"),a,b],check=True)
def words(sets,least,name,dim="512"): subprocess.run(["uv","run","--with","numpy","python",str(A/"prepare.py"),",".join(SETS[s].as_posix() for s in sets.split(",")),dim,str(A/f"{name}.init"),least,str(SETS["old"])+".scale"],check=True)
if __name__=="__main__":
    what,*rest=sys.argv[1:] or ["help"]
    if what=="race": race(rest[0],rest[1:])
    elif what=="table": table(*rest)
    elif what=="plot": plot(rest[0],rest[1:])
    elif what=="collect": collect(*rest)
    elif what=="words": words(*rest)
    elif what=="build": build(json.load(open(rest[0],encoding="utf-8")))
    else: print(__doc__)
