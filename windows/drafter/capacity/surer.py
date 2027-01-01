"""surer.py RUN : how much a better estimate of "will this guess be right" brings (adaptive speculation length, as in SpecDec++, arXiv 2405.19715).
Fits logistic models on 4/5 of the recorded texts and follows the passes on the other fifth, five times. Times are the engine's (p055.json)."""
import sys, numpy as np, verdict as V
PRICES=(.36,.40,.44,.48)
S=V.S; rng=np.random.default_rng(0)
def load(run,ext=".policy"):
    p=next(d/run for d in (V.T,V.H) if (d/f"{run}{ext}").exists()); d=np.fromfile(p.with_suffix(ext),"<f4").reshape(-1,12); head,g=d[:,:5].view("<i4"),d[:,5:]
    starts=np.flatnonzero(head[:,0]); spans=list(zip(starts,np.r_[starts[1:],len(head)])); e,c=S.calibrate(p); chance=np.stack([c[w,np.searchsorted(e[w],abs(g[:,w]),side="right")] for w in range(7)],1)
    return dict(p=p,head=head,g=g,spans=spans,chance=chance,copies=S.copy_rows(head,spans),reach=np.cumprod(g>0,axis=1).sum(1))
logit=lambda p: np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
pf=S.PROFILE; VER=np.array(pf["verify_ms"]); REP=np.array(pf["replay_ms"]); SEL=np.array(pf["select_ms"])
def features(D,i,hist,k):
    """What the engine knows when it judges guess k (0..6) of the pass that starts at i."""
    c=np.clip(abs(D["g"][i]),1e-4,1-1e-4); L=logit(c); x=[np.ones(len(i))]+[L[:,j] for j in range(k+1)]+[L[:,:k+1].min(1),np.minimum(L[:,k],0)]
    x+=[hist[:,0],hist[:,1],hist[:,2],(D["copies"][0][i]>0)*1.,(D["copies"][0][i]>0)*D["copies"][2][i]*1.]; return np.stack(x,1)
def fit(X,y,l2=3.):
    w=np.zeros(X.shape[1]); m=X.mean(0); s=X.std(0)+1e-6; m[0]=0; s[0]=1; Z=(X-m)/s
    for _ in range(12): p=1/(1+np.exp(-Z@w)); G=Z.T@(p-y)+l2*w; H=(Z*(p*(1-p))[:,None]).T@Z+l2*np.eye(len(w)); w-=np.linalg.solve(H,G)
    return lambda X: 1/(1+np.exp(-((X-m)/s)@w))
def fit_line(X,y,l2=3.):
    m=X.mean(0); s=X.std(0)+1e-6; m[0]=0; s[0]=1; Z=(X-m)/s; w=np.linalg.solve(Z.T@Z+l2*np.eye(Z.shape[1]),Z.T@y); return lambda X: ((X-m)/s)@w
def follow(D,texts,decide):
    """All passes of these texts at once, one step after the other. decide(i,hist) -> width, extended, whether the copy is taken."""
    at=np.array([a+np.flatnonzero(D["head"][a:b,1])[0] for a,b in (D["spans"][t] for t in texts)]); end=np.array([D["spans"][t][1]-7 for t in texts]); kind=np.array([D["head"][D["spans"][t][0],0] for t in texts])
    n=len(texts); words=np.zeros(n); ms=np.zeros(n); rep=np.zeros(n,int); hist=np.tile([.6,1.,.5],(n,1)); log=[]
    while (at<end).any():
        a=np.flatnonzero(at<end); i=at[a]; w,e,t=decide(i,hist[a]); got=np.minimum(w,np.where(t,D["copies"][3][i],D["reach"][i])); log.append((i,hist[a].copy()))
        ms[a]+=pf["draft3_ms"]+e*pf["extend4_ms"]+VER[w]+SEL[got]+REP[rep[a]]; words[a]+=1+got; rep[a]=got; at[a]+=1+got
        first=(got>0)*1.; hist[a,0]=.8*hist[a,0]+.2*first; hist[a,1]=np.minimum(got,3)/3; hist[a,2]=.8*hist[a,2]+.2*np.minimum(got,7)/7
    return np.array([[k,x,m] for k,x,m in zip(kind,words,ms)]),(np.concatenate([l[0] for l in log]),np.concatenate([l[1] for l in log]))
def rate(r): return 1000*np.mean([r[r[:,0]==k,1].sum()/r[r[:,0]==k,2].sum() for k in np.unique(r[:,0])])
def old(D,hist_free=None):
    def f(i,h):
        w,e,t=S.choose(D["chance"][i],tuple(x[i] for x in D["copies"])); return w,e,t
    return f
def learned(D,train,price,passes=2):
    """Fits on the places where passes start under the old rule, then on those under the new one."""
    rule=old(D)
    for _ in range(passes):
        i,h=follow(D,train,rule)[1]; right=D["reach"][i]; models=[]
        for k in range(7): m=right>=k; models.append(fit(features(D,i[m],h[m],k),(right[m]>k)*1.))
        def value(i,h,n): P=np.stack([models[k](features(D,i,h,k)) for k in range(n)],1); return P,P.cumprod(1).cumsum(1)
        cost=price*(VER-VER[0]); ext=price*pf["extend4_ms"]
        P,E=value(i,h,7); u=E-cost[1:]; gain=np.maximum(u.max(1)-np.maximum(u[:,:3].max(1),0),0); grow=fit_line(np.c_[features(D,i,h,2),P[:,:3].prod(1),P[:,:3].prod(1)**2,P[:,:3].prod(1)**3],gain)
        def rule(i,h,models=models,grow=grow):
            P,E=value(i,h,7); p3=P[:,:3].prod(1); e=grow(np.c_[features(D,i,h,2),p3,p3**2,p3**3])>ext; u=E-cost[1:]; u[~e,3:]=-9; best=np.maximum(u.max(1),0); w=np.where(u.max(1)>0,u.argmax(1)+1,0)
            n,dis,agree,_=(x[i] for x in D["copies"]); q=np.full((len(i),7),.85); q[:,0]=1-dis*np.where(agree,1-P[:,0],1.); cu=q.cumprod(1).cumsum(1)-cost[1:]; cu[np.arange(7)>=n[:,None]]=-9; t=cu.max(1)>best
            return np.where(t,cu.argmax(1)+1,w),e,t
    return rule
if __name__=="__main__":
    for run in sys.argv[1:]:
        D=load(run); n=len(D["spans"]); base=follow(D,range(n),old(D))[0]; print(run,"today's rule %.2f tok/s"%rate(base)); order=rng.permutation(n)
        i=follow(D,range(n),old(D))[1][0]; tr=rng.random(len(i))<.8; _,h=follow(D,range(n),old(D))[1]; right=D["reach"][i]        # how good are the estimates themselves? Mean log loss, lower is better
        for k in range(7):
            m=right>=k; a=m&tr; b=m&~tr; y=right[b]>k; ll=lambda p: -np.log(np.where(y,p,1-p)).mean(); q=fit(features(D,i[a],h[a],k),(right[a]>k)*1.)(features(D,i[b],h[b],k)); print("   guess %d: right %.3f, log loss of today's estimate %.4f, learned %.4f"%(k+1,y.mean(),ll(D["chance"][i[b],k]),ll(q)))
        for price in PRICES:
            out=[]
            for f in range(5): test=order[f::5]; train=np.setdiff1d(order,test); out.append((test,follow(D,test,learned(D,train,price))[0]))
            r=np.concatenate([x[1] for x in out]); print("  learned estimate, a millisecond is worth %.2f words: %.2f tok/s (%+.2f%%)"%(price,rate(r),100*(rate(r)/rate(base)-1)),flush=True)
