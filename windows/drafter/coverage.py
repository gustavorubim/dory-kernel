"""coverage.py : how many words of the answers are not in the drafter's list, for the old list and for lists made from all texts"""
import numpy as np
def answers(name):
    a=np.fromfile(name+".tokens","<i4"); at=0; out=[]
    while at+2<len(a) and at+2+a[at]<=len(a): n,p=a[at],a[at+1]; out.append(a[at+2+p:at+2+n]); at+=2+n
    return out
sets={"old":answers("batch/data"),"big0":answers("batch4/big0"),"big1":answers("batch4/big1")}
h=np.fromfile("train/all512.init","<i4",2); known=np.fromfile("train/all512.init","<i4",2+h[0])[2:]; inlist=np.zeros(131072,bool); inlist[known]=True
for k,v in sets.items(): x=np.concatenate(v); print(f"{k}: {len(v)} texts, {len(x)} words in answers, {100*(~inlist[x]).mean():.2f}% not in the list of {len(known)}")
# lists from old+big0 (and the first half of big1), tested on the second half of big1
half=len(sets["big1"])//2; count=np.bincount(np.concatenate(sets["old"]+sets["big0"]+sets["big1"][:half]),minlength=131072); test=np.concatenate(sets["big1"][half:])
for least in (1,2,3,4,6,8,12): l=count>=least; print(f"words used at least {least} times: {l.sum()}, missing in unseen texts {100*(~l[test]).mean():.2f}%")
