"""Draws the hill climb from the ledger. Standard library only.

  python3 bench/chart.py                                   mac/experiments/ledger.jsonl → mac/experiments/chart.html
  python3 bench/chart.py --ledger bench/demo_ledger.jsonl  made-up data, to see what it will look like
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dory2.0 hill climb</title>
<style>
:root{color-scheme:light;--surface:#fff;--text:#191919;--muted:#666;--grid:#e8e8e8;--best:#257de0;--lost:#8a8a8a}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface:#191919;--text:#efefef;--muted:#9c9c9c;--grid:#303030;--best:#338ced;--lost:#7d7d7d}}
*{box-sizing:border-box}
body{margin:0 auto;padding:32px 24px 64px;max-width:1080px;background:var(--surface);color:var(--text);font:15px/1.5 system-ui,sans-serif}
h1{font-size:24px;margin:0 0 4px}h2{font-size:16px;margin:0 0 2px}p{margin:0;color:var(--muted)}
.demo{border:1px solid var(--muted);border-radius:6px;padding:8px 12px;margin:0 0 20px;color:var(--text);font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin:20px 0 8px;font-size:13px;color:var(--muted)}
.legend svg{vertical-align:-3px;margin-right:6px}
.small{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:28px;margin-top:32px}
.small p{font-size:13px}
#main{overflow-x:auto}#main .plot{min-width:680px}
svg.plot{display:block;width:100%;height:auto;overflow:visible}
.plot text{fill:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}
.plot .name{fill:var(--text)}
.plot .hit{fill:transparent;cursor:default;outline:none}
.plot .hit:focus-visible{stroke:var(--text);stroke-width:1.5}
.scroll{overflow-x:auto;margin-top:36px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:7px 14px 7px 0;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--muted);font-weight:500;white-space:nowrap}
.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
#tip{position:fixed;pointer-events:none;max-width:300px;background:var(--surface);border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:13px;box-shadow:0 4px 16px #0003;display:none;z-index:2}
#tip b{display:block}#tip span{color:var(--muted)}
</style></head><body>
<div id="demo"></div>
<h1>Dory2.0 hill climb</h1><p id="lead"></p>
<div class="legend">
<span><svg width="22" height="14"><path d="M1 11H11V3H21" fill="none" stroke="var(--best)" stroke-width="2"/></svg>Best so far (main)</span>
<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="var(--best)"/></svg>Merged branch</span>
<span><svg width="14" height="14"><circle cx="7" cy="7" r="4" fill="var(--surface)" stroke="var(--lost)" stroke-width="2"/></svg>Rejected branch</span>
<span><svg width="14" height="14"><path d="M3 3L11 11M11 3L3 11" stroke="var(--lost)" stroke-width="2"/></svg>Failed a gate or crashed</span>
<span><svg width="22" height="14"><path d="M0 7H22" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 4"/></svg>llama.cpp baseline</span>
</div>
<div id="main"></div><div class="small" id="small"></div>
<div class="scroll"><table id="table"></table></div><div id="tip" role="status"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const rows=JSON.parse(document.getElementById('data').textContent),NS='http://www.w3.org/2000/svg';
const base=rows.filter(r=>r.kind==='baseline').pop(),exps=rows.filter(r=>r.kind==='experiment');
const get={score:r=>r.score,decode:r=>r.metrics?.decode,prefill:r=>r.metrics?.prefill,memory:r=>r.metrics?.memory};
const fmt={score:v=>v.toFixed(2)+'×',decode:v=>v.toFixed(1)+' tok/s',prefill:v=>v.toFixed(0)+' tok/s',memory:v=>v.toFixed(2)+' GB'};
const title={score:'Score against llama.cpp',decode:'Decode speed',prefill:'Prompt speed',memory:'Peak memory'};
const label=r=>'#'+r.id+(r.attempt>1?' try '+r.attempt:'');
const el=(p,t,a,txt)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(txt!=null)e.textContent=txt;p.append(e);return e};
const tip=document.getElementById('tip');
function show(r,x,y){tip.replaceChildren();const b=document.createElement('b');b.textContent=label(r)+' '+r.idea;tip.append(b);
  const m=r.metrics?['score','decode','prefill','memory'].map(k=>title[k].replace(' against llama.cpp','')+': '+fmt[k](get[k](r))):[];
  for(const s of[...m,r.verdict+': '+r.reason,r.date.slice(0,16).replace('T',' ')]){const d=document.createElement('div');const q=document.createElement('span');q.textContent=s;d.append(q);tip.append(d)}
  tip.style.display='block';const w=tip.offsetWidth,h=tip.offsetHeight;tip.style.left=Math.max(8,Math.min(innerWidth-w-8,x+14))+'px';tip.style.top=Math.max(8,y+h+20>innerHeight?y-h-12:y+14)+'px'}
const hide=()=>tip.style.display='none';
function ticks(lo,hi,n){const raw=(hi-lo)/n,p=10**Math.floor(Math.log10(raw)),s=[1,2,2.5,5,10].map(m=>m*p).find(s=>s>=raw),t=[];for(let v=Math.ceil(lo/s-1e-9)*s;v<=hi+s*1e-6;v+=s)t.push(v);return t}
function plot(host,key,W,H){
  const box=document.createElement('section'),h=document.createElement('h2'),p=document.createElement('p');h.textContent=title[key];
  p.textContent=key==='memory'?'Lower is better':'Higher is better';box.append(h,p);host.append(box);
  const ref=base&&get[key](base),vals=exps.map(get[key]).filter(v=>v!=null);if(ref!=null)vals.push(ref);if(!vals.length)return;
  const L=46,R=key==='score'?70:52,T=22,B=30,hi=Math.max(...vals)*1.08,s=el(box,'svg',{class:'plot',viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':title[key]+' by experiment; the table below has every value'});
  const X=i=>L+(W-L-R)*(exps.length<2?.5:i/(exps.length-1)),Y=v=>H-B-(H-T-B)*v/hi,num=v=>+v.toFixed(2)+'';
  for(const t of ticks(0,hi,key==='score'?5:4)){el(s,'line',{x1:L,x2:W-R,y1:Y(t),y2:Y(t),stroke:'var(--grid)'});el(s,'text',{x:L-8,y:Y(t)+4,'text-anchor':'end'},num(t))}
  const every=Math.ceil(exps.length/(key==='score'?14:6));exps.forEach((r,i)=>{if(i%every===0)el(s,'text',{x:X(i),y:H-8,'text-anchor':'middle'},'#'+r.id)});
  if(ref!=null){el(s,'line',{x1:L,x2:W-R,y1:Y(ref),y2:Y(ref),stroke:'var(--muted)','stroke-width':1.5,'stroke-dasharray':'6 4'});
    el(s,'text',{x:L+4,y:Y(ref)-6},'llama.cpp '+fmt[key](ref))}
  let best=null,path='',last=0;const marks=[];
  exps.forEach((r,i)=>{const v=get[key](r),won=r.verdict==='merge';
    if(best!=null&&v!=null&&!won)el(s,'line',{x1:X(last),y1:Y(best),x2:X(i),y2:Y(v),stroke:'var(--lost)','stroke-width':1,opacity:.45});
    if(won){path+=best==null?`M${X(i)} ${Y(v)}`:`H${X(i)}V${Y(v)}`;best=v;last=i}marks.push([r,i,v,won,best])});
  if(best!=null){el(s,'path',{d:path+`H${W-R}`,fill:'none',stroke:'var(--best)','stroke-width':2,'stroke-linejoin':'round'});el(s,'text',{class:'name',x:W-R+6,y:Y(best)+4},key==='score'?fmt.score(best):num(best))}
  for(const[r,i,v,won,b]of marks){const x=X(i),y=v!=null?Y(v):b!=null?Y(b):H-B;
    if(v==null){el(s,'path',{d:`M${x-4} ${y-4}l8 8m0 -8l-8 8`,stroke:'var(--surface)','stroke-width':6});el(s,'path',{d:`M${x-4} ${y-4}l8 8m0 -8l-8 8`,stroke:'var(--lost)','stroke-width':2})}
    else el(s,'circle',{cx:x,cy:y,r:won?5:4,fill:won?'var(--best)':'var(--surface)',stroke:won?'var(--surface)':'var(--lost)','stroke-width':2});
    const hit=el(s,'circle',{class:'hit',cx:x,cy:y,r:12,tabindex:0,'aria-label':`${label(r)} ${r.idea}: ${r.verdict}${v!=null?', '+fmt[key](v):''}`});
    hit.onpointermove=e=>show(r,e.clientX,e.clientY);hit.onpointerleave=hide;hit.onblur=hide;
    hit.onfocus=()=>{const q=hit.getBoundingClientRect();show(r,q.right,q.top)}}
}
if(rows.some(r=>r.demo)){const d=document.createElement('div');d.className='demo';d.textContent='Made-up data, only to show the layout. No experiment has been run.';document.getElementById('demo').append(d)}
const won=exps.filter(r=>r.verdict==='merge'),top_=won[won.length-1];
document.getElementById('lead').textContent=!base?'Nothing measured yet. The first row will be the llama.cpp baseline.':
  `${exps.length} attempts on ${new Set(exps.map(r=>r.id)).size} branches, ${won.length} merged.`+(top_?` Best score ${fmt.score(top_.score)}: ${fmt.decode(top_.metrics.decode)} in ${fmt.memory(top_.metrics.memory)}.`:'');
if(base){plot(document.getElementById('main'),'score',1032,380);for(const k of['decode','prefill','memory'])plot(document.getElementById('small'),k,330,210)}
const tb=document.getElementById('table'),tr=(cells,tag)=>{const t=document.createElement('tr');cells.forEach(([c,n])=>{const d=document.createElement(tag);d.textContent=c;if(n)d.className='n';t.append(d)});tb.append(t)};
if(rows.length){tr([['#'],['Idea'],['Verdict'],['Score',1],['Decode',1],['Prompt',1],['Memory',1],['KL',1]],'th');
rows.forEach(r=>tr([[label(r)],[r.idea],[r.verdict+': '+r.reason],...['score','decode','prefill','memory'].map(k=>[get[k](r)!=null?fmt[k](get[k](r)):'–',1]),[r.quality?r.quality.kl.toFixed(4):'–',1]],'td'))}
</script></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", type=Path, default=ROOT / "mac/experiments/ledger.jsonl")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    target = a.out or a.ledger.with_name("chart.html" if a.ledger.stem == "ledger" else a.ledger.stem + ".html")
    rows = [json.loads(l) for l in a.ledger.read_text().splitlines() if l.strip()] if a.ledger.exists() else []
    target.write_text(PAGE.replace("__DATA__", json.dumps(rows).replace("<", "\\u003c")))
    print(f"{len(rows)} rows → {target}")
