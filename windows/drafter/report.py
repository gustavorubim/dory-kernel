"""report.py OUT.html [RUNS] : the drafter climb as one page. RUNS: names to draw as lines, NAME=LABEL with commas between them
(otherwise the old trainer, the starting point and the champion)."""
import sys, json, html, pathlib, climb as C, pipeline as P
W,H=720,300; esc=html.escape; SHARE=[1,.8,.64]
def loss(v): v=v[:3]; return sum(a*b for a,b in zip(v,SHARE))/sum(SHARE[:len(v)])
def nice(lo,hi,n=5):
    import math
    if hi<=lo: hi=lo+1
    raw=(hi-lo)/n; m=10**math.floor(math.log10(raw)); step=next(k*m for k in (1,2,2.5,5,10) if k*m>=raw); a=math.floor(lo/step)*step; t=[a]
    while t[-1]<hi-1e-9: t.append(t[-1]+step)
    return t
def frame(xs,ys,xname,right=130,fx="{:,.0f}",fy="{:.1f}",zero=False):
    tx,ty=nice(0 if zero else min(xs),max(xs)),nice(min(ys),max(ys)); L,T,B=46,12,42
    X=lambda v:L+(W-L-right)*(v-tx[0])/(tx[-1]-tx[0]); Y=lambda v:T+(H-T-B)*(ty[-1]-v)/(ty[-1]-ty[0])
    s=[f'<line class="grid" x1="{L}" x2="{W-right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text x="{L-7}" y="{Y(v)+4:.1f}" text-anchor="end">{fy.format(v)}</text>' for v in ty]
    s+=[f'<text x="{X(v):.1f}" y="{H-B+18}" text-anchor="middle">{fx.format(v)}</text>' for v in tx]+[f'<text x="{(L+W-right)/2:.0f}" y="{H-4}" text-anchor="middle">{xname}</text>']
    return s,X,Y
def lines_chart(series,xname,fy="{:.1f}",thin=()):
    """series: (label, colour number, points)"""
    series=[x for x in series if len(x[2])>1]
    if not series: return "<p class=soft>No data yet.</p>"
    s,X,Y=frame([p[0] for x in series for p in x[2]],[p[1] for x in series for p in x[2]],xname,fy=fy,zero=True); at=[]
    for label,k,pts in series:
        s.append(f'<polyline class="l{k}" points="'+" ".join(f"{X(a):.1f},{Y(b):.1f}" for a,b in pts)+'"/>')
        s+=[f'<circle class="hit" cx="{X(a):.1f}" cy="{Y(b):.1f}" r="9"><title>{esc(label)}: {b:.3f} at {a:,.0f}</title></circle>' for a,b in pts]
    for label,k,pts in sorted(series,key=lambda x:Y(x[2][-1][1])):
        y=Y(pts[-1][1])+4
        while any(abs(y-o)<16 for o in at): y+=1
        at.append(y); a,b=pts[-1]; s.append(f'<circle class="d{k}" cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4"/><text class="name" x="{X(a)+10:.1f}" y="{y:.1f}">{esc(label)}</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img">{"".join(s)}</svg>'
def scatter(points):
    """points: (label, cost in percent of a pass, words per pass, chosen)"""
    if len(points)<2: return "<p class=soft>No data yet.</p>"
    s,X,Y=frame([p[1] for p in points],[p[2] for p in points],"time of the drafter, in % of a pass of the large model",right=110,fx="{:.1f}",fy="{:.2f}",zero=True); best=-1; edge=[]
    for p in sorted(points,key=lambda p:(p[1],-p[2])):
        if p[2]>best: best=p[2]; edge.append(p)
    s.append('<polyline class="edge" points="'+" ".join(f"{X(p[1]):.1f},{Y(p[2]):.1f}" for p in edge)+'"/>'); taken=[]
    for label,x,y,chosen in sorted(points,key=lambda p:(not p[3],-p[2])):
        s.append(f'<circle class="{"d0" if chosen else "dot"}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{6 if chosen else 4.5}"><title>{esc(label)}: {y:.3f} words per pass, costs {x:.1f}% of a pass</title></circle>')
        bx,by=X(x)+9,Y(y)+4
        if not any(abs(by-b)<13 and abs(bx-a)<100 for a,b in taken): taken.append((bx,by)); s.append(f'<text class="name" x="{bx:.1f}" y="{by:.1f}">{esc(label)}</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img">{"".join(s)}</svg>'
def climb_chart(rows,start):
    if not rows: return "<p class=soft>No data yet.</p>"
    best=start; steps=[(0,start)]; dots=[]; taken=[]
    for i,r in enumerate(rows,1):
        v=best*(1+r["gain"]); dots.append((i,v,r))
        steps.append((i,best))
        if r["verdict"]=="merge": best=v; steps.append((i,best))
    s,X,Y=frame([0,len(rows)],[p[1] for p in steps]+[d[1] for d in dots],"tries",right=130,fy="{:.2f}",zero=True)
    s.append('<polyline class="l0" points="'+" ".join(f"{X(a):.1f},{Y(b):.1f}" for a,b in steps)+'"/>')
    for i,v,r in dots:
        m=r["verdict"]=="merge"; s.append(f'<circle class="{"d0" if m else "dot"}" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="{5.5 if m else 4}"><title>{esc(r["name"])}: {100*r["gain"]:+.1f}%, {r["verdict"]}</title></circle>')
        if m:
            t=f'{r["name"].replace("_"," ")} {100*r["gain"]:+.1f}%'; x=X(i)-9; y=Y(v)-9
            while any(abs(y-b)<14 and x-7*len(t)<c and x>a for a,b,c in taken): y-=14
            left=x-7*len(t)<50; x=X(i)+9 if left else x; taken.append((x,y,x+7*len(t)) if left else (x-7*len(t),y,x)); s.append(f'<text class="name" text-anchor="{"start" if left else "end"}" x="{x:.1f}" y="{y:.1f}">{esc(t)}</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img">{"".join(s)}</svg>'
def bars(rows,unit):
    """rows: (label, value, kind), kind 0: grey, 1: ours, 2: an estimate"""
    top=max(r[1] for r in rows); s=[]; h=34
    for i,(label,v,kind) in enumerate(rows):
        w=(W-330)*v/top; y=i*h+6; s.append(f'<text class="name" x="0" y="{y+15}">{esc(label)}</text><path class="b{kind}" d="M190 {y}h{w-4:.1f}q4 0 4 4v14q0 4 -4 4h-{w-4:.1f}z"><title>{esc(label)}: {v:.1f} {unit}</title></path><text class="name" x="{198+w:.1f}" y="{y+15}">{f"about {v:.0f} (estimate)" if kind==2 else f"{v:.1f}"}</text>')
    return f'<svg viewBox="0 0 {W} {len(rows)*h+4}" role="img">{"".join(s)}</svg>'
def table(head,rows): return "<div class=wide><table><tr>"+"".join(f"<th>{h}</th>" for h in head)+"</tr>"+"".join("<tr>"+"".join(f"<td>{c}</td>" for c in r)+"</tr>" for r in rows)+"</table></div>"
CSS="""<style>:root{color-scheme:light dark;--bg:#fff;--ink:#191919;--soft:#666;--grid:#e6e6e6;--dot:#b0b0b0;--s0:#257de0;--s1:#f47230;--s2:#00b894}@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#333;--dot:#6a6a6a;--s0:#338ced;--s1:#e76624;--s2:#00a888}}
body{font:16px/1.5 system-ui;background:var(--bg);color:var(--ink);max-width:760px;margin:0 auto;padding:24px 16px}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 4px}p{margin:4px 0 10px}.soft{color:var(--soft)}svg{width:100%;height:auto;display:block}text{font-size:12px;fill:var(--soft)}text.name{fill:var(--ink)}.grid{stroke:var(--grid)}polyline{fill:none;stroke-width:2;stroke-linejoin:round}.l0{stroke:var(--s0)}.l1{stroke:var(--s1)}.l2{stroke:var(--s2)}.d0{fill:var(--s0)}.d1{fill:var(--s1)}.d2{fill:var(--s2)}.d0,.d1,.d2,.dot{stroke:var(--bg);stroke-width:2}.dot{fill:var(--dot)}.b0{fill:var(--dot)}.b1{fill:var(--s0)}.b2{fill:none;stroke:var(--s0);stroke-width:1.5;stroke-dasharray:5 3}.edge{stroke:var(--dot);stroke-width:1.5}.hit{fill:transparent}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:20px;margin:20px 0}.tiles b{display:block;font-size:28px;line-height:1.2}.tiles span{color:var(--soft);font-size:14px}.wide{overflow-x:auto}table{border-collapse:collapse;font-size:14px;width:100%}td,th{padding:5px 14px 5px 0;text-align:left;border-bottom:1px solid var(--grid);font-variant-numeric:tabular-nums;white-space:nowrap}</style>"""
def page(out,chosen=None,title="The drafter's hill climb"):
    champion=json.load(open(C.CHAMPION)) if C.CHAMPION.exists() else {"run":"base"}; ledger=[r for r in C.ledger() if "gain" in r]
    fresh=json.load(open(A/"again.json")) if (A/"again.json").exists() else {}
    for r in ledger: r.update(fresh.get(r["name"],{})); r["drafting"]=json.load(open(A/f"runs/{r['name']}.result.json")).get("drafting",0)
    chosen=chosen or [("prior","Old trainer"),("base","Starting point")]+([(champion["run"],"Champion")] if champion["run"]!="base" else []); color={n:{"prior":1,"base":2}.get(n,0) if len(chosen)>1 else 0 for n,_ in chosen}
    if len(set(color.values()))<len(color): color={n:i for i,(n,_) in enumerate(chosen)}
    L={n:P.lines(n) for n,_ in chosen}
    def smooth(n):
        pts=[(l["step"],loss(l["learning"])) for l in L[n] if l["what"]=="learn"] or [(l["step"],loss(l["learning"])) for l in L[n] if l["what"]=="step"]; k=max(1,len(pts)//40); return [(pts[i+k-1][0],sum(p[1] for p in pts[i:i+k])/k) for i in range(0,len(pts)-k+1,k)]
    tests=lambda n:[l for l in L[n] if l["what"]=="step"]; mean=lambda v:sum(v)/len(v)
    learn=lines_chart([(t,color[n],smooth(n)) for n,t in chosen],"training steps"); unseen=lines_chart([(t,color[n],[(l["step"],mean([loss(x["loss"]) for x in l["tests"]])) for l in tests(n)]) for n,t in chosen],"training steps")
    time=lines_chart([(t,color[n],[(l["seconds"]/60,mean([x["few"] for x in l["tests"]])) for l in tests(n)]) for n,t in chosen],"minutes of training",fy="{:.2f}")
    speed=[]
    for n,t in chosen:
        v=tests(n)
        if v: speed.append([esc(t),f"{v[-1]['step']:,}",f"{v[-1]['seconds']/60:.1f}",f"{1000*v[-1]['seconds']/v[-1]['step']:.0f} ms",f"{2048*v[-1]['step']/v[-1]['seconds']:,.0f}",f"{max(mean([x['few'] for x in l['tests']]) for l in v):.3f}"])
    points={}; tiles=""
    for name,file in (("engine","engine"),("base","base")):
        f=A/f"runs/{file}.result.json"
        if f.exists(): r=json.load(open(f)); points[name]=("today's engine" if name=="engine" else "starting point",100*r["drafting"],r["words"],False)
    for r in ledger:
        if r["track"] not in ("optimiser","efficiency") or r["name"]==champion["run"]: points[r["name"]]=(r["name"].replace("_"," "),100*r["drafting"],r["words"],r["name"]==champion["run"])
    e,c=(json.load(open(A/f"runs/{n}.result.json")) if (A/f"runs/{n}.result.json").exists() else None for n in ("engine",champion["run"]))
    if e and c:
        test=json.load(open(A/"engine_test.json")).get("judge",{}) if (A/"engine_test.json").exists() else {}; real=test.get("after") if test.get("run")==json.load(open(C.CHAMPION))["run"] else None
        g=c["kept"]/e["kept"]; tiles=f'<div class=tiles><div><b>{e["kept_words"]:.2f} → {c["kept_words"]:.2f}</b><span>words per pass: drafter in the engine now, and the champion</span></div><div><b>{100*(g-1):+.1f}%</b><span>drafter score, on texts kept for the end</span></div><div><b>{len(ledger)}</b><span>tries so far, {sum(r["verdict"]=="merge" for r in ledger)} merged</span></div></div><h2>Speed of the whole engine</h2><p class=soft>Tokens per second for one conversation on the RTX 4070. '+("The last bar is measured in a test copy of the engine, on the judge's questions. The judge itself has not run it yet." if real else "The last bar assumes that the gain of the champion carries over fully. The judge of the engine has not measured it yet.")+'</p>'+bars([("llama.cpp (baseline)",64.15,0),("Our engine now",241.5,1),("With the champion",real or 241.5*g,1 if real else 2)],"tokens per second")
        if (A/"engine_test.json").exists():
            t=json.load(open(A/"engine_test.json")); tiles+=f'<h2>Test in the real engine</h2><p class=soft>{esc(t["note"])}</p>'+table(["Questions","Drafter in the engine now","Champion","Speed","Words per pass"],[[esc(x["what"]),f'{x["before"]:.0f} tok/s',f'{x["after"]:.0f} tok/s',f'<b>{100*(x["after"]/x["before"]-1):+.1f}%</b>',f'{x["words"][0]:.2f} → {x["words"][1]:.2f}'] for x in t["rows"]])
    rows=[[f"<span title=\"{esc(r['why'])}\">"+esc(r["name"].replace("_"," "))+"</span>",r["track"],f'{100*r["gain"]:+.1f}%',esc(r["expect"]),r["verdict"],f'{r["words"]:.2f}',f'{100*r["drafting"]:.1f}%',f'{r["minutes"]:.0f}'] for r in ledger]
    start=json.load(open(A/"runs/base.result.json"))["score"] if (A/"runs/base.result.json").exists() else 1
    runners=[("two_layers","Adam, 6,000",1),("muon_short","Muon",0),("normuon_short","NorMuon",2)]; race=""
    if all(P.final(n) for n,_,_ in runners):
        curve=lambda n:[(l["step"],mean([loss(x["loss"]) for x in l["tests"]])) for l in P.lines(n) if l["what"]=="step"]
        race='<h2>The optimisers</h2><p class=soft>Loss on unseen texts, for the same network and the same texts. Muon and NorMuon ran 4,500 steps. A step of theirs takes 14% longer than one of Adam.</p>'+lines_chart([(t,k,curve(n)) for n,t,k in runners],"training steps",fy="{:.2f}")
    body=f'''<h1>{title}</h1><p class=soft>A small network guesses the next words, and the large model checks them all in one pass. The more guesses are right, the faster the engine writes. The large model decides every word, so the text stays the same.</p>{tiles}
<h2>Loss on the texts it learns from</h2><p class=soft>Lower is better. Mean over the three guesses.</p>{learn}
<h2>Loss on texts it has never seen</h2><p class=soft>This shows whether it really learns, or only remembers.</p>{unseen}
<h2>What a minute of training buys</h2><p class=soft>Words per pass on unseen texts, against training time.</p>{time}{table(["Trainer","Steps","Minutes","Time per step","Tokens per second","Best words per pass"],speed) if speed else ""}
{race}<h2>Quality against compute</h2><p class=soft>Each dot is one design, trained equally long. Up is better, left is cheaper. The line joins the ones that nothing beats at their price. The cost is the time that all guesses take, compared with a pass of the large model.</p>{scatter(list(points.values()))}
<h2>The climb</h2><p class=soft>The line is the champion's score, grey dots are tries that were not good enough.</p>{climb_chart(ledger,start)}<p class=soft>Updated {__import__("time").strftime("%H:%M on %d %B %Y")}. The champion is <b>{esc(champion["run"].replace("_"," "))}</b>.</p>{table(["Try","Track","Gain","Expected","Verdict","Words per pass","Cost","Minutes"],rows) if rows else ""}'''
    pathlib.Path(out).write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>{CSS}<body>{body}</body></html>',encoding="utf-8"); print("wrote",out)
A=C.A
if __name__=="__main__":
    page(sys.argv[1],[tuple((x+"="+x).split("=")[:2]) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else None)
