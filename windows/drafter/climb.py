"""The drafter's own hill climb. The champion is a list of options in champion.json; a try changes something and has to beat it.

  climb.py score NET.odds.all [WORDS] [MB]   the score of a trained drafter, from its guesses on texts that it never saw
  climb.py noise                             trains the champion three times with other random numbers: how much is luck?
  climb.py run QUEUE.json [MOST]             tries the entries that have no result yet, one after the other
  climb.py table                             the ledger

An entry: {"name", "track", "why", "expect", "change": {...}}. The change goes on top of the champion of that moment.
Needs numpy: uv run --with numpy python climb.py ..."""
import sys, json, pathlib, time, subprocess, statistics as st, numpy as np
import pipeline as P
A=P.A; LEDGER=A/"ledger.jsonl"; CHAMPION=A/"champion.json"; NOISE=A/"noise.json"
PASS=[1,1.09,1.12,1.15]+[1.55]*4        # time of a pass that checks 0 to 7 guesses, in plain passes, as measured in the engine
LAYERS,REST=6.54e-10,3.71e-10           # plain passes per byte of the drafter's layers, and of its other matrices. Measured in the engine on
                                        # 30 December: a second layer (14.1 MB for three guesses) took 0.92% of a pass, all the rest (33.3 MB) 1.23%.
ENGINE=2.836e9; NOW=28.7e6              # the engine's memory, and the part of it that is today's drafter

def size(c,words):
    """Bytes in memory, bytes read in a pass that makes all guesses (a byte per weight, and the notes as floats), and the time for them in passes."""
    d,W=c.get("dim",512),c.get("ahead",3); o=c.get("options",{}); L,own,block=o.get("layers",1),o.get("untied",0),o.get("block",0); ff=c.get("ffx",4)*d
    among=block and o.get("among",0); heads=c.get("heads",8); each=L*(2*ff*d+2*d*heads*d//8+(4*d*d if among else 0)); note=d*c.get("kvh",heads)//8; r=o.get("latent",0); shared=r and o.get("shared",0)
    # With a latent only r numbers of a word are kept (once if the layers share them): the engine turns the question into the latent's space instead.
    if r: each+=2*L*note*r
    notes=(1 if shared else L)*r*508*4 if r else L*2*note*508*4; tables=2*words*d*(2 if block==3 else 1); aux=ff*d if o.get("aux") else 0
    memory=9216*d+tables+(W if own else 1)*(each+d*d+aux)+((1 if shared else L)*r*d if r else L*2*note*d)+notes
    if block==4: memory+=(1 if among else 2*(W-1))*d*d
    looks=o.get("looks",3) if block==4 else 1
    read=9216*d+looks*W*(words*d*(2 if block==3 else 1)+each+d*d+aux+notes)
    layers=looks*W*(each+notes)
    if block:                               # these guess all words at once, so each layer runs once per look. Only DSpark's small table goes word by word.
        layers=looks*(each+notes); read=9216*d+layers+looks*words*d+(W*words*d if block==3 else 0)
    return memory,read,LAYERS*layers+REST*(read-layers)
def passes(path,W,time):
    """For each test text: its kind, and the words, time and passes that it takes, with as many guesses as pay off."""
    d=np.fromfile(path,dtype=np.float32).reshape(-1,2+W); head=d[:,:2].view(np.int32); g=d[:,2:]
    starts=np.flatnonzero(head[:,0]); ends=np.r_[starts[1:],len(d)]; ok=g>0; sure=np.minimum(np.abs(g),1)
    edges=np.array([.2,.3,.4,.5,.6,.7,.8,.9,.95,.98,.995]); chance=np.zeros_like(sure)      # how often a guess is right, by how sure the drafter is
    for w in range(W):
        m=(g[:,w]>-1.5)&np.all(ok[:,:w],axis=1); b=np.searchsorted(edges,sure[:,w])
        for k in range(len(edges)+1): s=m&(b==k); chance[b==k,w]=(ok[s,w].sum()+1)/(s.sum()+3)
    cost=np.array(PASS[:W+1])+time; reach=np.cumprod(ok,axis=1).sum(1); expect=np.c_[np.ones(len(d)),1+np.cumsum(np.cumprod(chance,axis=1),axis=1)]; best=None
    for rate in (1.4,1.6,1.8,2.0,2.2,2.5):
        n=np.argmax(expect-rate*cost,axis=1); out=[]
        for a,b in zip(starts,ends):
            answer=np.flatnonzero(head[a:b,1]); words=count=0; t=0.
            if len(answer):
                i=a+answer[0]
                while i<b-W: r=1+min(n[i],reach[i]); words+=r; t+=cost[n[i]]; count+=1; i+=r
            out.append((head[a,0],words,t,count))
        out=np.array(out,float); v=mean(out)
        if best is None or v>best[0]: best=v,out
    return best[1]
def mean(t,top=1,under=2): return float(np.mean([t[t[:,0]==k,top].sum()/t[t[:,0]==k,under].sum() for k in np.unique(t[:,0])]))      # each kind of question counts the same
def share(memory): return (ENGINE/(ENGINE-NOW+memory))**.5
def score(path,W=3,memory=NOW,time=.0215):
    """Words in the time of a plain pass, times the memory's share of the engine's score. Also the plain number of words per pass."""
    t=passes(path,W,time); return mean(t)*share(memory),mean(t,1,3)
def luck(a,b):
    """How much the ratio of two drafters would vary with other test texts: draws the same texts for both, 500 times."""
    rng=np.random.default_rng(1); r=[]
    for _ in range(500):
        pick=np.concatenate([rng.choice(np.flatnonzero(a[:,0]==k),(a[:,0]==k).sum()) for k in np.unique(a[:,0])]); r.append(mean(b[pick])/mean(a[pick]))
    return float(np.std(r))

def known(c): return int(np.fromfile(A/f"{c.get('init','all512')}.init","<i4",1)[0])
def train(name,c):
    """Trains it unless that is done already. Returns the scores on the texts for choosing, and on the ones kept for the end."""
    e={"name":name,**c}; P.build([e])
    if not P.final(name):
        with open(A/f"runs/{name}.log","w") as log: subprocess.run(P.command(e),stdout=log,stderr=subprocess.STDOUT)
    return result(name,c)
def result(name,c):
    f=P.final(name)
    if not f: raise RuntimeError(open(A/f"runs/{name}.log").read()[-400:])
    W=c.get("ahead",3); memory,read,time=size(c,known(c)); t={k:passes(A/f"runs/{name}.{x}.all",W,time) for k,x in (("choose","odds"),("kept","odds2"))}; m=share(memory)
    steps=[l for l in P.lines(name) if l["what"]=="step"]
    r={"score":mean(t["choose"])*m,"words":mean(t["choose"],1,3),"kept":mean(t["kept"])*m,"kept_words":mean(t["kept"],1,3),"kinds":[x["few"] for x in f["tests"]],"mb":memory/1e6,"read_mb":read/1e6,"drafting":time,"minutes":steps[-1]["seconds"]/60 if steps else 0,"texts":t["choose"]}
    held=next(l for l in P.lines(name) if l["what"]=="held"); w=(1,.8,.64); r["loss"]=float(np.mean([sum(a*b for a,b in zip(x["loss"],w))/sum(w[:len(x["loss"])]) for x in held["tests"]])); r["steps"]=min(c.get("options",{}).get("steps",6000),1e9) if steps else 0
    if steps: r["minutes"]=held["seconds"]/60
    json.dump(plain(r),open(A/f"runs/{name}.result.json","w")); return r
def with_change(c,change):
    c=json.loads(json.dumps(c)); o={**c.get("options",{}),**change.get("options",{})}; c.update({k:v for k,v in change.items() if k!="options"}); c["options"]={k:v for k,v in o.items() if v is not None}; return c
def ledger(): return [json.loads(l) for l in open(LEDGER,encoding="utf-8")] if LEDGER.exists() else []
def write(row):
    row={"when":time.strftime("%Y-%m-%dT%H:%M:%S"),**row}
    with open(LEDGER,"a",encoding="utf-8") as f: f.write(json.dumps(row)+"\n")
def plain(r): return {k:np.round(v,4).tolist() for k,v in r.items() if k!="texts"}
def noise():
    c=json.load(open(CHAMPION)); r=[train(c["run"] if k==1 else f"{c['run']}_{k}",with_change({x:v for x,v in c.items() if x!="run"},{"options":{"seed":k}} if k>1 else {})) for k in (1,2,3)]; s=[x["score"] for x in r]
    json.dump({"scores":s,"spread":st.stdev(s)/st.mean(s)},open(NOISE,"w")); print("scores",[round(x,3) for x in s],"spread %.2f%%"%(100*st.stdev(s)/st.mean(s)),flush=True)
def run(queue,most=99):
    """An architecture or data set is merged when its score is at least 0.5% higher, and by too much to be luck (1.65 standard
    deviations of both kinds of luck). An optimiser is also merged when it reaches the champion's loss on unseen texts with at
    least 10% fewer steps and no more minutes, while the score stays (at most 0.25% lower, in two runs each)."""
    done={r["name"] for r in ledger()}
    for e in json.load(open(queue,encoding="utf-8")):
        if e["name"] in done: continue
        if most==0: return
        most-=1
        champion=json.load(open(CHAMPION)); seed=json.load(open(NOISE))["spread"]; base={k:v for k,v in champion.items() if k!="run"}; c=with_change(base,e["change"]); old=train(champion["run"],base)
        if c["init"][0]=="@":                   # the same words in another width
            name=f"{base['init']}_{c['init'][1:]}"
            if not (A/f"{name}.init").exists(): P.words("old,big0,big1",f"@{A.as_posix()}/{base['init']}.init",name,c["init"][1:])
            c["init"]=name
        try: new=train(e["name"],c)
        except (RuntimeError,SystemExit) as x: write({"name":e["name"],"track":e["track"],"change":e["change"],"verdict":"invalid","why":str(x)[-300:]}); print(e["name"],"failed:",str(x)[-300:],flush=True); continue
        gain=new["score"]/old["score"]-1; texts=luck(old["texts"],new["texts"]); tries=1; bar=lambda n:max(.005,1.65*(texts**2+2*seed**2/n)**.5)
        if .3*bar(1)<gain<1.5*bar(1):           # too close to call: once more for both, with other random numbers
            a,b=train(champion["run"]+"_2",with_change(base,{"options":{"seed":2}})),train(e["name"]+"_2",with_change(c,{"options":{"seed":2}})); gain=(gain+b["score"]/a["score"]-1)/2; tries=2
        fewer=1-new["steps"]/old["steps"]; training=e["track"] in ("optimiser","efficiency")
        if training and fewer>=.1 and gain>-.01 and tries==1: a,b=train(champion["run"]+"_2",with_change(base,{"options":{"seed":2}})),train(e["name"]+"_2",with_change(c,{"options":{"seed":2}})); gain=(gain+b["score"]/a["score"]-1)/2; tries=2
        same=training and fewer>=.1 and new["loss"]<=old["loss"]+.01 and new["minutes"]<=old["minutes"] and gain>=-.0025
        verdict="probe" if e.get("probe") else "merge" if same or gain>=bar(tries) else "reject"
        write({**{k:e[k] for k in ("name","track","why","source","expect","change")},"against":champion["run"],"gain":round(gain,4),"bar":round(bar(tries),4),"tries":tries,"verdict":verdict,"fewer_steps":round(fewer,3),"less_time":round(1-new["minutes"]/old["minutes"],3),**plain(new)})
        if verdict=="merge": json.dump({**c,"run":e["name"]},open(CHAMPION,"w"),indent=1)
        print(f"{verdict:7} {e['name']:18} {100*gain:+.1f}% (bar {100*bar(tries):.1f}%, expected {e['expect']}), score {new['score']:.3f}, {new['words']:.2f} words per pass, {new['mb']:.0f} MB, {new['minutes']:.0f} min",flush=True)
def again():
    """Scores every try once more, after the formula has changed. The ledger stays as it is; this only prints what would differ."""
    c={"sets":"old,big0,big1","init":"all512","options":{}}; at="base"; fresh={}; result("engine",c); result("prior",c); result("base",c)
    for r in ledger():
        if "gain" not in r: continue
        new=with_change(c,r["change"]); new["init"]=f"{c['init']}_{new['init'][1:]}" if new["init"][0]=="@" else new["init"]; a,b=result(at,c),result(r["name"],new); gains=[b["score"]/a["score"]-1]
        if r["tries"]==2: gains.append(result(r["name"]+"_2",with_change(new,{"options":{"seed":2}}))["score"]/result(at+"_2",with_change(c,{"options":{"seed":2}}))["score"]-1)
        gain=sum(gains)/len(gains); fresh[r["name"]]={"gain":gain,"score":b["score"]}; print(f"{r['name']:16} {r['verdict']:7} {100*r['gain']:+.2f}% -> {100*gain:+.2f}% (bar {100*r['bar']:.2f}%), score {r['score']:.3f} -> {b['score']:.3f}, kept {b['kept']:.3f}, drafting takes {100*b['drafting']:.2f}% of a pass")
        if r["verdict"]=="merge": c,at=new,r["name"]
    json.dump(fresh,open(A/"again.json","w"),indent=1)
def table():
    for r in ledger(): print(f"{r['when'][11:16]} {r['verdict']:7} {r['track']:12} {r['name']:18}"+(f" {100*r['gain']:+5.1f}%  score {r['score']:.3f}  kept {r['kept']:.3f}  {r['words']:.2f} words per pass  {r['mb']:.0f} MB" if "gain" in r else ""))
if __name__=="__main__":
    what,*rest=sys.argv[1:] or ["help"]
    if what=="result": print(plain(result(rest[0],json.loads(rest[1]) if len(rest)>1 else {})))
    elif what=="score": print("score %.3f, %.3f words per pass"%score(rest[0],int(rest[1]) if len(rest)>1 else 3))
    elif what=="noise": noise()
    elif what=="run": run(rest[0],int(rest[1]) if len(rest)>1 else 99)
    elif what=="table": table()
    elif what=="again": again()
    else: print(__doc__)
