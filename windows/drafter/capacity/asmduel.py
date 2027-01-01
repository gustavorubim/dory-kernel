"""asmduel.py A B [OUT.json] : the Windows judge's own quality test and five paired rounds, for two engine folders here. It writes no ledger row."""
import sys, json, pathlib
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R/"windows/bench")); import run as j
A,B=H/sys.argv[1],H/sys.argv[2]; j.preflight(); j.cool_down()
q=j.quality(B); print("quality",q,flush=True); a,b=j.duel(A,B); base=j.baseline()
ratios=[j.score(y,x) for x,y in zip(a,b)]; ma,mb=j.median(a),j.median(b)
r=dict(a=sys.argv[1],b=sys.argv[2],quality=q,median_a=ma,median_b=mb,score_a=j.score(ma,base),score_b=j.score(mb,base),ratios=ratios,ratio=sorted(ratios)[len(ratios)//2],wins=sum(x>1 for x in ratios))
print(json.dumps(r,indent=1)); json.dump(r,open(H/(sys.argv[3] if len(sys.argv)>3 else f"duel_{A.name}_{B.name}.json"),"w"),indent=1)
