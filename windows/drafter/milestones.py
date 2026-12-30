"""milestones.py NAME,... [EVERY] : prints a line whenever one of these runs has done another EVERY steps, or is finished. Ends with the last one."""
import sys, time, pipeline as P
names=sys.argv[1].split(","); every=int(sys.argv[2]) if len(sys.argv)>2 else 4000; seen={}
def now(n): s=[l["step"] for l in P.lines(n) if l["what"]=="step"]; return "finished" if P.final(n) else max(s,default=0)//every*every
for n in names: seen[n]=now(n)
while any(v!="finished" for v in seen.values()):
    time.sleep(10)
    for n in names:
        v=now(n)
        if v!=seen[n]: seen[n]=v; v and print(f"{n}: {v if v=='finished' else f'step {v:,}'}",flush=True)
