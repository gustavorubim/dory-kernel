"""study.py [FILE] [STEPS] [SETS] : trains every entry of FILE (queue2.json) that has no result yet, one after the other, with equal steps, words, texts and seed."""
import json, sys, time, climb as C, pipeline as P
FILE,STEPS=(sys.argv+["queue2.json"])[1] if len(sys.argv)>1 else "queue2.json",int(sys.argv[2]) if len(sys.argv)>2 else 6000
COMMON={"sets":sys.argv[3] if len(sys.argv)>3 else "old,big0,big1,real0,real1","init":"all512"}
def config(e): return {**COMMON,**{k:v for k,v in e.items() if k in("kvh","heads","dim","ahead","ffx","sets","init")},"options":{"steps":STEPS,**e["options"]}}
def main():
    while True:
        while (P.A/"hold").exists(): time.sleep(2)       # a judge or a timing needs the graphics card for itself
        todo=[e for e in json.load(open(FILE,encoding="utf-8")) if not P.final(e["name"])]
        if not todo: break
        e=todo[0]
        try: r=C.plain(C.train(e["name"],config(e)))
        except (RuntimeError,SystemExit) as x: print("FAILED",e["name"],str(x)[-300:],flush=True); return 1
        print("DONE %-16s score %.4f  kept %.4f  words %.4f  loss %.4f  %.1f MB  drafting %.2f%% of a pass  %.1f min"%(e["name"],r["score"],r["kept"],r["words"],r["loss"],r["mb"],100*r["drafting"],r["minutes"]),flush=True)
if __name__=="__main__": sys.exit(main())
