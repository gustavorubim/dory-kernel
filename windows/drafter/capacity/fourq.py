"""fourq.py OLD NEW : how much a test with four questions of 96 words can miss. Counts passes on 48 varied questions, then draws many sets of four."""
import sys, json, pathlib, numpy as np
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R/"windows/bench")); import run as j
raw=np.fromfile(R/"build/real/exam.bin","<i4"); exam=[]; at=0
while at<len(raw): n=int(raw[at]); exam.append(raw[at+1:at+1+n].tolist()); at+=1+n
Q=json.load(open(R/"build/fresh.json"))[:24]+exam[5::18][:24]; W=j.prompts()["warmup"]; c=[]
for name in sys.argv[1:3]:
    e=j.Engine(H/name); e.generate(W,8); c.append([int((np.diff(e.generate(q,96)[2])>.0015).sum()) for q in Q]); e.close()
a,b=map(np.array,c); rng=np.random.default_rng(0); s=rng.integers(0,48,(100000,4)); g=100*(a[s].sum(1)/b[s].sum(1)-1); every=100*(a.sum()/b.sum()-1)
print(f"all 48: {a.sum()} -> {b.sum()} passes, {every:+.1f}%. Fewer on {(b<a).sum()} questions, the same on {(b==a).sum()}, more on {(b>a).sum()}")
print(f"four questions: middle {np.median(g):+.1f}%, 90% of the draws from {np.percentile(g,5):+.1f}% to {np.percentile(g,95):+.1f}%. Zero or less in {100*(g<=0).mean():.0f}% of the draws, below +3.2% in {100*(g<3.16).mean():.0f}%")
for k in (8,16,48): s=rng.integers(0,48,(20000,k)); h=100*(a[s].sum(1)/b[s].sum(1)-1); print(f"{k} questions: 90% from {np.percentile(h,5):+.1f}% to {np.percentile(h,95):+.1f}%, zero or less in {100*(h<=0).mean():.0f}%")
