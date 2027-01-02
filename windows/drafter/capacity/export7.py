"""export7.py NAME OUT.bin : a finished seven-guess network of any number of layers, in the engine's format, with windows/src/guesser/export.py's rounding.
Fewer keys than heads (GQA) are written out in full: every head of a group gets a copy of the group's keys, so the engine needs no change."""
import sys, os, json, pathlib, numpy as np
R=next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir()); SCALE=R/"build/batch/data.scale"; BINS,WORDS,IN,FF,HEADS=12,7,9216,2048,8
def export(net,odds,out,quiet=False):
    f=open(net,"rb"); dim,n,padded,_=np.frombuffer(f.read(16),"<i4"); known=np.frombuffer(f.read(4*n),"<i4")
    take=lambda r,c: np.frombuffer(f.read(r*c*4),"<f4").reshape(r,c)
    V=take(dim,IN)/(16*np.fromfile(SCALE,"<f4")); E=take(padded,dim)[:n]; U=take(padded,dim)[:n]; A=take(dim,dim); left=os.path.getsize(net)-f.tell()-4*WORDS*dim; per=lambda k: 4*(2*FF*dim+2*dim*dim+2*k*dim*dim//HEADS)
    layers,keys=next((l,k) for l in range(1,7) for k in (8,4,2) if l*per(k)==left); W=[]
    for l in range(layers):
        y={"C":take(FF,dim),"D":take(dim,FF).T,"Q":take(dim,dim)}
        for k in "KX": y[k]=np.repeat(take(keys*dim//HEADS,dim).reshape(keys,dim//HEADS,dim),HEADS//keys,0).reshape(dim,dim)
        y["O"]=take(dim,dim); W.append(y)
        if l==0: take(WORDS,dim)
    assert not f.read(1); worst=[0]
    def pack(m,cols=False):
        col=np.abs(m).max(0)+1e-12 if cols else np.ones(m.shape[1],"f4"); row=np.abs(m/col).max(1)/127+1e-12; q=np.round(m/col/row[:,None]).astype("i1")
        if m.any(): worst[0]=max(worst[0],float(np.sqrt(((q*row[:,None]*col-m)**2).mean()/(m**2).mean())))
        return row.astype("<f4").tobytes()+(col.astype("<f4").tobytes() if cols else b"")+q.tobytes()
    o=np.fromfile(odds,"<f4").reshape(-1,3); edges,chances=[],[]
    for w in range(WORDS):
        s,ok=o[o[:,0]==w][:,1:].T; e=np.quantile(s,np.linspace(0,1,BINS+1)[1:-1]); lv=np.searchsorted(e,s,side="right"); edges.append(e); chances.append(np.maximum.accumulate([(ok[lv==b].sum()+1)/((lv==b).sum()+3) for b in range(BINS)]))
    b=np.array([dim,n,FF,layers,0],"<i4").tobytes()+np.array(edges,"<f4").tobytes()+np.array(chances,"<f4").tobytes()+known.astype("<i4").tobytes()+pack(V,True)+pack(E)+pack(U)+pack(A)
    for y in W: b+=b"".join(pack(y[k]) for k in "QOCD")
    for y in W: b+=pack(y["K"])+pack(y["X"])
    pathlib.Path(out).write_bytes(b); print(f"{layers} layers, {keys} keys, {len(b)/1e6:.1f} MB, largest rounding error {worst[0]:.3f}",out)
if __name__=="__main__":
    p=sys.argv[1]; p=p if os.path.exists(p+".net") else str(R/"build/attention/arena/runs"/p); export(p+".net",p+".odds",sys.argv[2])
