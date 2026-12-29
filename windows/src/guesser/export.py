"""export.py NET SCALE OUT.bin : 8-bit numbers, and how often a guess is right for 12 levels of the network's own confidence"""
import sys, numpy as np
net,scale,out=sys.argv[1:4]; BINS,WORDS,IN=12,3,9216
f=open(net+".net","rb"); dim,n,padded,attention=np.frombuffer(f.read(16),"<i4"); known=np.frombuffer(f.read(4*n),"<i4")
def take(r,c): return np.frombuffer(f.read(r*c*4),"<f4").reshape(r,c)
V=take(dim,IN); E=take(padded,dim)[:n]; U=take(padded,dim)[:n]; A=take(dim,dim); C=take(4*dim,dim); D=take(dim,4*dim).T
notes=[take(dim,dim) for _ in range(4)] if attention else []
V=V/(16*np.fromfile(scale,"<f4"))
def pack(m,cols=False):
    col=np.abs(m).max(0)+1e-12 if cols else np.ones(m.shape[1],"f4"); row=np.abs(m/col).max(1)/127+1e-12; q=np.round(m/col/row[:,None]).astype("i1")
    err=np.sqrt(((q*row[:,None]*col-m)**2).mean()/(m**2).mean()); print("  rounding error %.3f of"%err,m.shape)
    return row.astype("<f4").tobytes()+(col.astype("<f4").tobytes() if cols else b"")+q.tobytes()
o=np.fromfile(net+".odds","<f4").reshape(-1,3); edges,chances=[],[]
for w in range(WORDS):
    s,ok=o[o[:,0]==w][:,1:].T; e=np.quantile(s,np.linspace(0,1,BINS+1)[1:-1]); lv=np.searchsorted(e,s,side="right")
    c=[(ok[lv==b].sum()+1)/((lv==b).sum()+3) for b in range(BINS)]; edges.append(e); chances.append(np.maximum.accumulate(c)); print("  right",ok.mean().round(3),"by confidence",np.round(chances[-1],2))
b=np.array([dim,n,4*dim],"<i4").tobytes()+np.array(edges,"<f4").tobytes()+np.array(chances,"<f4").tobytes()+known.astype("<i4").tobytes()+pack(V,True)+pack(E)+pack(U)+pack(A)+pack(C)+pack(D)+b"".join(pack(m) for m in notes)
open(out,"wb").write(b); print("  %.1f MB, %d words"%(len(b)/1e6,n))
