"""Run the existing local batched teacher once, then check the complete packed output."""
import argparse
import collections
import json
import shutil
import subprocess
import time
import numpy as np
from common import HERE, ROOT, BUILD, NIGHT, preflight, remaining, digest
from fresh import BINARY, lists

EXE = BUILD / "batch4/windows/build/dory.exe"
SCALE = BUILD / "batch/data.scale"
BASE = NIGHT / "new"
MODEL = ROOT / "models/Dory2.0-4B-NVFP4"


def generate():
    info = json.loads((HERE/"fresh.json").read_text())
    assert info["sha256"] == digest(BINARY)
    assert digest(EXE) == "0e075723730ba1ae22eabafa27bab13b88a8259201255fb0b25bc2570ee79149"
    assert digest(SCALE) == "3016878ec3634eefe4569d202b46ba3f077f210541ea8e8ffb46b2ba85739194"
    assert shutil.disk_usage(NIGHT).free > 28*2**30
    assert not any(BASE.with_suffix(ext).exists() for ext in (".states4",".log",".tokens"))
    args = [str(EXE),"--model",str(MODEL),"--loops","2","--ctx","1024","--prompts",str(BINARY),
            "--out",str(BASE),"--longest","600","--seconds","3000","--scale",str(SCALE),"--depths","7"]
    time.sleep(6)
    preflight(6800,need=7000)
    started=time.monotonic()
    with BASE.with_suffix(".log").open("x") as log:
        subprocess.run(args,cwd=BUILD,check=True,timeout=3070,stdout=log,stderr=subprocess.STDOUT)
    print("Teacher seconds",round(time.monotonic()-started,1),flush=True)


def audit():
    data = np.fromfile(BASE.with_suffix(".tokens"),"<i4")
    wanted = collections.Counter(lists(BINARY))
    expected = sum(wanted.values())
    start=rows=emitted=targets=windows=0
    while start<len(data):
        size,prompt=map(int,data[start:start+2])
        assert 0 < prompt < size <= 1025
        seq=data[start+2:start+2+size]
        assert len(seq)==size and int(seq.min())>=0 and int(seq.max())<131072
        key=tuple(seq[:prompt].tolist())
        assert wanted[key]>0
        wanted[key]-=1
        n=size-1
        rows+=n
        emitted+=size-prompt
        for skip in range(0,max(1,n-128),384):
            end=min(n-skip,512)
            first=max(prompt-skip,128 if skip else 0)
            if end-first>=8:
                windows+=1
                targets+=end-first
        start+=size+2
    assert sum(wanted.values())==0 and start==len(data)
    states=BASE.with_suffix(".states4")
    assert states.stat().st_size==rows*4608
    info=dict(prompts=expected,windows=windows,rows=rows,emitted=emitted,first_targets=targets,
              tokens_sha256=digest(BASE.with_suffix(".tokens")),states_sha256=digest(states))
    print(json.dumps(info),flush=True)
    (HERE/"teacher.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--generate",action="store_true")
    if parser.parse_args().generate:
        generate()
    audit()
