"""same.py TREE_A TREE_B N... : how far apart are the scores of two engines after prompts of N tokens?"""
import sys, os, json, subprocess, tempfile, numpy as np
import pathlib; R=str(next(p for p in pathlib.Path(__file__).resolve().parents if (p/"mac").is_dir())); sys.path.insert(0,R+"/windows/bench"); import run
P=run.prompts(); ids=P["speed"][3]["ids"]; ns=list(map(int,sys.argv[3:])); got=[]
def ask(t):
    p=subprocess.Popen([os.path.join(t,"windows/build/dory.exe"),"--model",str(run.ROOT/run.CFG["model"]),"--loops","2","--ctx","4096"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    p.stdout.readline(); out=[]
    for n in ns:
        for shift in (0,40):
            f=tempfile.mktemp(); p.stdin.write(json.dumps({"op":"logits","prompt":ids[shift:shift+n],"positions":[n-1],"out":f})+"\n"); p.stdin.flush(); p.stdout.readline(); out.append(np.fromfile(f,np.float32)); os.remove(f)
    p.stdin.close(); p.wait(); return out
a,b=ask(sys.argv[1]),ask(sys.argv[2])
for k,(x,y) in enumerate(zip(a,b)): print(f"{ns[k//2]} tokens: largest difference {abs(x-y).max():.5f}, scores from {x.min():.1f} to {x.max():.1f}, same best word: {x.argmax()==y.argmax()}")
