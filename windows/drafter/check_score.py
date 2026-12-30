"""How much of a score is luck in the choice of the test texts? Draws the texts again 1,000 times, for one drafter and for the difference of two."""
import numpy as np, climb as C, pathlib
print("words in the list:",C.known({}),"| today's drafter by size(): memory %.1f MB, read per pass %.1f MB"%tuple(x/1e6 for x in C.size({},C.known({}))))
for d in (256,512,768,1024): print(d,"wide: %.1f MB, reads %.1f MB"%tuple(x/1e6 for x in C.size({"dim":d},18176)))
def per_text(path,W,rate=1.8):
    d=np.fromfile(path,dtype=np.float32).reshape(-1,2+W); head=d[:,:2].view(np.int32); g=d[:,2:]; starts=np.flatnonzero(head[:,0]); ends=np.r_[starts[1:],len(d)]
    ok=g>0; reach=np.cumprod(ok,axis=1).sum(1); out=[]
    for a,b in zip(starts,ends):
        ans=np.flatnonzero(head[a:b,1]); w=t=0
        if len(ans):
            i=a+ans[0]
            while i<b-W: r=1+min(3,reach[i]); w+=r; t+=1.15; i+=r
        out.append((w,t))
    return np.array(out)
a,b=(per_text(f"../{n}",w) for n,w in (("feat.odds2.all",3),("att7.odds2.all",7))); rng=np.random.default_rng(1); print(len(a),"texts,",int(a[:,0].sum()),"words;",len(b),"texts in the other")
n=min(len(a),len(b)); pick=rng.integers(0,n,(1000,n)); s=lambda x:x[pick,0].sum(1)/x[pick,1].sum(1)
print("one drafter: %.2f%% spread by the texts"%(100*s(a[:n]).std()/s(a[:n]).mean()))
print("difference of two on the same texts: %.2f%%"%(100*(s(b[:n])/s(a[:n])).std()))
