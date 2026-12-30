"""prof_guess.py TREE CHARACTERS : where the time of a pass goes, from the engine's own profile"""
import sys,os,json,time,pathlib; R=str(next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir())); sys.path.insert(0,R+"/windows/bench"); import run
os.environ["DORY_PROFILE"]="1"; e=run.Engine(sys.argv[1]); e.generate(run.prompts()["warmup"],16)
for ids in json.load(open(R+"/build/fresh.json"))[:3]: e.generate(ids,96)
time.sleep(.1); print(open(e.log.name,"rb").read().decode()[-int(sys.argv[2]):]); e.close()
