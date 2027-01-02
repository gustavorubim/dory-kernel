"""Untimed host-only tracing for three pinned verifiers. Do not change their device programs."""
import argparse
import json
import os
import shutil
import subprocess as sp
import sys
import numpy as np
from common import ROOT, AGENT, HERE, LAB, digest
from investigate import original, AT
from play import Engine
from stage import replace, instrument, stage, WEIGHTS, path
sys.path.insert(0,str(HERE.parents[1]/"agentic-prefix"))
import build as prefix

BASE=LAB/"score-traces"
NAMES={"D029":"1022f21","C055":"1022f21","C061":"725ac13"}
PROBE=r"""        if (const char *dest = getenv("DORY_SCORE_TRACE")) {
            static FILE *f = create(dest);
            words.erase(std::remove_if(words.begin(), words.end(), [&](const Best &b) {
                return b.token == top.token;
            }), words.end());
            Best next = winner(words, x);
            if (fwrite(&top, sizeof(Best), 1, f) != 1 || fwrite(&next, sizeof(Best), 1, f) != 1 ||
                fwrite(x, sizeof(float), WIDTH, f) != WIDTH) fail("score trace write failed");
        }
        return top.token;"""


def host(src):
    return replace(instrument(src),"        return top.token;",PROBE)


def make(name):
    rev={**NAMES,"C064":"d43c6dd","C060":"e3d9cb42b8efa1e8b4a1290ff3d903e1d926c895"}[name]
    windows=BASE/name/"windows"
    src=windows/"src"
    src.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(AGENT/"study_buffer.h",src/"study_buffer.h")
    if name=="D029":
        prefix.ASMCOPY=windows/"asm/derived"
        prefix.instrument=host
        prefix.build_asm()
        exe=prefix.ASMCOPY/"build/dory.exe"
        assert digest(prefix.ASMCOPY/"build/assembled.cubin")==prefix.DEVICE
    else:
        for rel in ("src/dory.cpp","src/shared.h","src/kernels.cu","src/json.h","build.cmd"):
            (windows/rel).write_bytes(sp.check_output(["git","show",f"{rev}:windows/{rel}"],cwd=ROOT))
        cpp=src/"dory.cpp"
        cpp.write_text(host(cpp.read_text(encoding="utf8")),encoding="utf8")
        sp.run(["cmd.exe","/d","/c","build.cmd"],cwd=windows,check=True,timeout=180)
        exe=windows/"build/dory.exe"
    WEIGHTS[name]=WEIGHTS["R"]
    stage("trace",name,exe)


def capture(name,single):
    r=original()
    dest=BASE/(name+("-single" if single else "-spec")+".dat")
    if dest.exists():
        raise FileExistsError(dest)
    os.environ["DORY_SCORE_TRACE"]=str(dest)
    try:
        with Engine("trace",name,single=single) as e:
            result=e.ask(r["prompt"],r["n"])
    finally:
        os.environ.pop("DORY_SCORE_TRACE")
    rows=read(dest)
    assert rows["id"].tolist()==result["out"]
    p=rows[AT]
    print(name,single,int(p["id"]),float(p["score"]),int(p["other"]),float(p["second"]),flush=True)


def read(file):
    return np.fromfile(file,dtype=[("score","<f4"),("id","<i4"),("second","<f4"),("other","<i4"),
                                   ("hidden","<f4",3072)])


def summarize():
    output={}
    ref=read(BASE/"C061-single.dat")
    assert ref["id"].tolist()==original()["out"]
    for key in NAMES:
        for mode in ("single","spec"):
            rows=read(BASE/f"{key}-{mode}.dat")
            assert len(rows)==len(ref)==160
            p=rows[AT]
            dif=np.any(rows["hidden"].view("u4")!=ref["hidden"].view("u4"),axis=1)
            output[key+"-"+mode]=dict(exe=digest(path("trace",key)),top=int(p["id"]),
                score=float(p["score"]),other=int(p["other"]),other_score=float(p["second"]),
                differences=np.flatnonzero(rows["id"]!=ref["id"]).tolist(),
                first_state=int(np.argmax(dif)) if dif.any() else None,
                states_different=int(dif[:AT+1].sum()),
                max_state_at_offset=float(np.max(abs(ref[AT]["hidden"]-p["hidden"]))))
    print(json.dumps(output,indent=2))
    with (HERE/"score-check.json").open("x") as f:
        json.dump(dict(device=prefix.DEVICE,offset=AT,results=output),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["build","run","report"])
    p.add_argument("names",nargs="*")
    a=p.parse_args()
    if a.action=="report":
        summarize()
    else:
        for name in a.names or NAMES:
            if a.action=="build":
                make(name)
            else:
                for single in (True,False):
                    capture(name,single)
