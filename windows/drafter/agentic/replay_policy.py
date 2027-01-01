"""Development-only replay of the seven-position policy using fixed 055 costs."""
from lab import RUNS, ARENA, ROOT, HERE
import sys
import json,numpy as np
profile=json.loads((ROOT/'windows/drafter/coupled/p055.json').read_text())
price=np.array([.09,.15,.21,1.29,1.38,1.41,1.47],np.float32)
def run(name):
    old=name in ('more_text','again','again2')
    f=(ARENA if old else RUNS)/(name+'.bin')
    meta=np.fromfile(f,'<i4',5)
    # The per-distance layout only changes matrices after the identical calibration and token tables.
    assert list(meta[:4])==[512,meta[1],2048,2] and meta[4] in (0,1)
    bins=np.fromfile(f,'<f4',7*23,offset=20)
    edges=bins[:77].reshape(7,11); conf=bins[77:].reshape(7,12)
    known=set(np.fromfile(f,'<i4',meta[1],offset=20+4*7*23).tolist())
    d=np.fromfile(((ARENA/'runs') if old else RUNS)/(name+'.policy'),'<f4').reshape(-1,12)
    h=d[:,:5].view('<i4'); g=d[:,5:]
    starts=np.flatnonzero(h[:,0]);assert len(starts)==458
    c=np.stack([v[np.searchsorted(e,abs(x),side='right')] for e,v,x in zip(edges,conf,g.T)],axis=1)
    mass=c.cumprod(axis=1)
    ext=mass[:,2]>=np.float32(.55)
    value=mass.cumsum(axis=1)-price
    value[~ext,3:]=-np.inf
    width=np.argmax(np.c_[np.zeros(len(g),'f'),value],axis=1)
    benefit=np.maximum(0,value.max(1))
    correct=(g>0).cumprod(axis=1).sum(1)
    traces=[]; windows=[]; firstcheck=[]
    for idx,(start,end) in enumerate(zip(starts,list(starts[1:])+[len(h)])):
        kind=h[start,0]
        tokens=[int(h[start,2])]+h[start:end,3].tolist()
        assert tokens[:-1]==h[start:end,2].tolist()
        firstcheck.append(np.all((g[start:end-1,0]>0)==(h[start:end-1,4]==h[start+1:end,3])))
        recent={}; times=0.;npas=0;replay=0
        ini=start+np.flatnonzero(h[start:end,1])[0];i=ini
        for j in range(start,end-7):
            z=j-start+2
            two=tuple(tokens[z-2:z]);three=tuple(tokens[z-3:z]) if z>=3 else ()
            pat=three if three in recent else two
            if i==j:
                w=width[i]; ne=correct[i]; cp=False; n=ne
                if pat in recent:
                    k=recent[pat];size=min(7,z-k)
                    p=np.full(size,.85,'f')
                    p[0]=1-(.4 if len(pat)==3 else .65)*(1-c[i,0] if tokens[k]==h[i,4] else 1)
                    gain=p.cumprod().cumsum()-price[:size]
                    if gain.max()>benefit[i]:
                        cp=True;w=gain.argmax()+1;n=0
                        while n<size and tokens[k+n]==tokens[z+n]: n+=1
                a=min(w,n)
                ms=profile['draft3_ms']+int(ext[i])*profile['extend4_ms']+profile['verify_ms'][w]+profile['select_ms'][a]+profile['replay_ms'][replay]
                times+=ms;npas+=1
                miss=(a<w); target=tokens[z+a] if miss else -1
                recalled=target in tokens[max(0,z-508):z]
                traces.append((idx,kind,i,w,a,ne,int(cp),int(ext[i]),ms,int(miss),int(target in known),int(recalled),target,float(c[i,0]),int(g[i,0]>0)))
                replay=a;i+=1+a
            if three:recent[three]=z
            recent[two]=z
        windows.append((kind,i-ini,times,npas))
    assert all(firstcheck)
    tr=np.asarray(traces)
    win=np.asarray(windows)
    by=np.array([win[win[:,0]==k].sum(axis=0) for k in (1,2,3)])
    speed=by[:,1]/by[:,2]*1000
    return dict(passes=len(tr),tpp=float((by[:,1]/by[:,3]).mean()),estimated_tps=float(speed.mean()),
                                                    accepted_ge=[float((tr[:,4]>=k).mean()) for k in range(1,8)],zeros=int((tr[:,4]==0).sum())),h[:,:4]

def update(names):
    out=HERE/"ordinary.json"
    results=json.loads(out.read_text()) if out.exists() else {}
    reference=None
    for name in dict.fromkeys(["again2",*names]):
        stats,tokens=run(name)
        if reference is None:
            reference=tokens
        assert np.array_equal(tokens,reference)
        results[name]=stats
        print(name,stats["passes"],round(stats["tpp"],4),round(stats["estimated_tps"],2))
    out.write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    update(sys.argv[1:])
