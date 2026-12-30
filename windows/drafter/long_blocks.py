"""long_blocks.py : how much could blocks of seven words bring at best? Joins the three guesses made at a word with the ones made three and six words
later. Those know the model's states up to there, which a real drafter wouldn't, so this is more than any design can reach."""
import json, numpy as np, climb as C, pipeline as P
def run(name,half,cost8,time3,per_guess,W=7,only=None):
    own=next(l for l in P.lines(name) if l["what"]=="final"); own=len(own["tests"][0]["right"])      # how many words it guesses itself
    d=np.fromfile(C.A/f"runs/{name}.{half}.all",dtype=np.float32).reshape(-1,2+own); head=d[:,:2].view(np.int32); g3=d[:,2:]; n=len(d)
    starts=np.flatnonzero(head[:,0]); ends=np.r_[starts[1:],n]; g=np.zeros((n,W),np.float32); end_of=np.zeros(n,int)
    for a,b in zip(starts,ends): end_of[a:b]=b
    for j in range(W): at=np.arange(n)+own*(j//own); ok=at<end_of; g[ok,j]=g3[at[ok],j%own]
    ok=g>0; sure=np.minimum(np.abs(g),1); edges=np.array([.2,.3,.4,.5,.6,.7,.8,.9,.95,.98,.995]); chance=np.zeros_like(sure)
    for w in range(W):
        m=(g[:,w]>-1.5)&(g[:,w]!=0)&np.all(ok[:,:w],axis=1); b=np.searchsorted(edges,sure[:,w])
        for k in range(len(edges)+1): s=m&(b==k); chance[b==k,w]=(ok[s,w].sum()+1)/(s.sum()+3)
    pass_=np.array([1,1.09,1.12,1.15]+[cost8]*4); time=np.array([time3+per_guess*max(0,k-3) for k in range(W+1)]); cost=pass_+time; allowed=np.arange(W+1)<=(only or W)
    reach=np.cumprod(ok,axis=1).sum(1); expect=np.c_[np.ones(n),1+np.cumsum(np.cumprod(chance,axis=1),axis=1)]; best=None
    for rate in (1.4,1.6,1.8,2.0,2.2,2.5,2.8):
        v=expect-rate*cost; v[:,~allowed]=-9; k=np.argmax(v,axis=1); out=[]; long=0; total=0
        for a,b in zip(starts,ends):
            answer=np.flatnonzero(head[a:b,1]); words=count=0; t=0.
            if len(answer):
                i=a+answer[0]
                while i<b-W: r=1+min(k[i],reach[i]); words+=r; t+=cost[k[i]]; count+=1; long+=k[i]>3; total+=1; i+=r
            out.append((head[a,0],words,t,count))
        out=np.array(out,float); s=C.mean(out)
        if best is None or s>best[0]: best=s,C.mean(out,1,3),long/total
    return best
if __name__=="__main__":
    for half in ("odds","odds2"):
        base=run("longer",half,1.51,.0308,0,only=3); print(half,"three words: %.3f words in the time of a pass, %.3f per pass"%base[:2])
        for label,cost8,each in (("1.51 (measured), each extra guess 1%",1.51,.0097),("1.51, extra guesses for free",1.51,0),("1.30, extra guesses for free",1.30,0),("1.20, extra guesses for free",1.20,0)):
            b=run("longer",half,cost8,.0308,each); print("  up to seven, pass over eight words costs %-38s %.3f (%+.1f%%), %.3f per pass, long blocks in %.0f%% of passes"%(label+":",b[0],100*(b[0]/base[0]-1),b[1],100*b[2]))
