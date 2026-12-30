"""export.py NET SCALE OUT.bin LAYERS OWN : a trained net as 8-bit numbers for the engine, with how often a guess is right for 12 levels
of its own confidence. LAYERS: its layers. OWN: 1 if every guess has weights of its own."""
import sys, numpy as np
net,scale,out,layers,own=sys.argv[1:4]+[int(x) for x in sys.argv[4:6]]; BINS,WORDS,IN=12,3,9216
f=open(net+".net","rb"); dim,n,padded,attention=np.frombuffer(f.read(16),"<i4"); known=np.frombuffer(f.read(4*n),"<i4")
def take(r,c): return np.frombuffer(f.read(r*c*4),"<f4").reshape(r,c)
import os
size=os.path.getsize(net+".net")-16-4*n; V=take(dim,IN); E=take(padded,dim)[:n]; U=take(padded,dim)[:n]; A={1:take(dim,dim)}
kinds=WORDS if own else 1; rest=size//4-dim*IN-2*padded*dim-WORDS*dim          # what is left holds the layers, A for guess 3 and P
each=(rest-(dim*dim if not own else 2*dim*dim)-layers*2*dim*dim)//(layers*kinds)-2*dim*dim; ff=each//(2*dim); print("hidden layer",ff); assert ff*2*dim==each and ff%128==0
W={}
def layer(l,i,notes):
    W["C",l,i]=take(ff,dim); W["D",l,i]=take(dim,ff).T; W["Q",l,i]=take(dim,dim)
    if notes: W["K",l]=take(dim,dim); W["X",l]=take(dim,dim)
    W["O",l,i]=take(dim,dim)
layer(0,0,True); take(WORDS,dim)
for l in range(1,layers): layer(l,0,True)
for i in range(1,kinds):
    if i>1: A[i]=take(dim,dim)
    for l in range(layers): layer(l,i,False)
assert not f.read(1)
V=V/(16*np.fromfile(scale,"<f4"))
def pack(m,cols=False):
    col=np.abs(m).max(0)+1e-12 if cols else np.ones(m.shape[1],"f4"); row=np.abs(m/col).max(1)/127+1e-12; q=np.round(m/col/row[:,None]).astype("i1")
    err=np.sqrt(((q*row[:,None]*col-m)**2).mean()/(m**2).mean()); print("  rounding error %.3f of"%err,m.shape)
    return row.astype("<f4").tobytes()+(col.astype("<f4").tobytes() if cols else b"")+q.tobytes()
o=np.fromfile(net+".odds","<f4").reshape(-1,3); edges,chances=[],[]
for w in range(WORDS):
    s,ok=o[o[:,0]==w][:,1:].T; e=np.quantile(s,np.linspace(0,1,BINS+1)[1:-1]); lv=np.searchsorted(e,s,side="right")
    c=[(ok[lv==b].sum()+1)/((lv==b).sum()+3) for b in range(BINS)]; edges.append(e); chances.append(np.maximum.accumulate(c)); print("  right",ok.mean().round(3),"by confidence",np.round(chances[-1],2))
b=np.array([dim,n,ff,layers,own],"<i4").tobytes()+np.array(edges,"<f4").tobytes()+np.array(chances,"<f4").tobytes()+known.astype("<i4").tobytes()+pack(V,True)+pack(E)+pack(U)
for i in sorted(A): b+=pack(A[i])
for i in range(kinds):
    for l in range(layers): b+=b"".join(pack(W[k,l,i]) for k in "QOCD")
for l in range(layers): b+=pack(W["K",l])+pack(W["X",l])
open(out,"wb").write(b); print("  %.1f MB, %d words"%(len(b)/1e6,n))
