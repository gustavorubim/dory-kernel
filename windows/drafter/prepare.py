"""prepare.py DATA DIM OUT LEAST SCALE : (LEAST @FILE takes the list of another drafter) the words that the model uses, and a first version of E and U from the model's own embedding and head"""
import sys, pathlib, numpy as np, collections
R=str(next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir())); sys.path.insert(0,R+"/tools")
data,dim,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]
count=np.zeros(131072,int); answers=np.zeros(131072,int)
for which,name in enumerate(data.split(",")):
    a=np.fromfile(name+".tokens","<i4"); at=k=0
    while at+2<len(a) and at+2+a[at]<=len(a):
        n,p=a[at],a[at+1]; k+=1
        if which<3 and (k-1)%50 in (0,25): at+=2+n; continue        # train.cu tests with these texts, so their words must not count
        answers+=np.bincount(a[at+2+p:at+2+n],minlength=131072); count+=np.bincount(a[at+2:at+2+n],minlength=131072); at+=2+n
for k in (1,2,3,4,6,8): w=answers>=k; print(f"used at least {k} times in answers: {w.sum()} words, {answers[w].sum()/answers.sum():.2%} of all answers")
if out=="-": sys.exit()
known=np.fromfile(sys.argv[4][1:],"<i4",2+np.fromfile(sys.argv[4][1:],"<i4",1)[0])[2:] if sys.argv[4][0]=="@" else np.where(answers>=int(sys.argv[4]))[0]; padded=(len(known)+127)//128*128
from reference import W
def small(m,name):
    m=np.asarray(m,np.float32); m=m-m.mean(0); c=m.T@m; w,v=np.linalg.eigh(c.astype(np.float64)); v=v[:,::-1][:,:dim].astype(np.float32); w=np.maximum(w[::-1],0)
    print(name,"keeps %.0f%% of the variance in %d of 3072 directions"%(100*w[:dim].sum()/w.sum(),dim)); return m@v
E=small(W("model.embed_tokens.weight")[known],"embedding"); U=small(W("lm_head.weight")[known],"head")
E/=np.sqrt((E**2).mean()); U/=np.sqrt((U**2).sum(1).mean())
rng=np.random.default_rng(0)
def pad(m): return np.concatenate([m,np.zeros((padded-len(m),dim),np.float32)]).astype("<f4")
open(out,"wb").write(np.array([len(known),padded],"<i4").tobytes()+known.astype("<i4").tobytes()+pad(E).tobytes()+pad(U*1.0).tobytes()+np.concatenate([W("lm_head.weight")[known]*(16*np.fromfile(sys.argv[5],"<f4")[:3072]),np.zeros((padded-len(known),3072),np.float32)]).astype("<f4").tobytes())
c=count[known]; print(len(known),"words,",padded,"padded; words seen once:",(c==1).sum())
