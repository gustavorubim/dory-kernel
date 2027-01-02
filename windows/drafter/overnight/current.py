"""Matched diagnostics on the judge-built Windows 064. Never write to an engine tree."""
import argparse
import json
import shutil
import subprocess as sp
from common import AGENT, HERE, NIGHT, ROOT, RUNS, digest
from context_cost import CONTROL, EXE, FRESH, raw
from panels import record
from stage import BINS, path, stage

REV = "d43c6dd7246d21b4860075538f87e18aabba7db7"
BINARY = "849253307d9dad68e83cd8c9f2e8bb1547a91a3ff9efb3dc3bb6b2dcd109443d"
ORIGINAL = ROOT/"worktrees/win-064-short-verify"
WORK = NIGHT/"cuda064"


def committed(name):
    data = sp.check_output(["git","show","HEAD:windows/drafter/overnight/"+name], cwd=HERE)
    assert (HERE/name).read_bytes().replace(b"\r\n",b"\n")==data.replace(b"\r\n",b"\n")
    return json.loads(data)


def selected(arm):
    if arm=="reference":
        return "R"
    spec=committed("selection-second.json" if arm=="text" else "agent-selection.json")
    name=spec["selected"]
    if not name:
        raise ValueError("No eligible candidate")
    sha=spec["selection"][name]["net"] if arm=="text" else spec["arms"][name]["sha256"]
    assert record(name)==sha
    return name


def prepare(name):
    key=WORK/name
    exe=key/EXE
    net=key/"windows/src/guesser.bin"
    sha=record(name)
    if not exe.exists():
        sp.run(["git","diff","--exit-code",REV,"--","windows/src","windows/build.cmd"],
               cwd=ORIGINAL,check=True)
        assert digest(ORIGINAL/EXE)==BINARY
        exe.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ORIGINAL/EXE,exe)
    assert digest(exe)==BINARY
    if not net.exists():
        source=ORIGINAL/"windows/src/guesser.bin" if name=="R" else RUNS/(name+".bin")
        assert digest(source)==sha
        net.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source,net)
    assert digest(net)==sha
    return key


def validate(name, check_only=False):
    tree=prepare(name)
    file=HERE/f"raw-judge064-{name}.json"
    if not file.exists() and not check_only:
        observed=raw(tree)
        observed.update(revision=REV, weights=name, net=digest(tree/"windows/src/guesser.bin"))
        with file.open("x") as f:
            json.dump(observed,f,indent=2)
            f.write("\n")
    row=json.loads(file.read_text())
    assert row==dict(control=CONTROL,candidate=BINARY,fixture=FRESH,requests=40,positions=390,
                     values=51118080,different_bits=0,top1_mismatch=0,max_abs=0,greedy=865,
                     revision=REV,weights=name,net=record(name))


def pin():
    """Use exactly the judge-built executable for the optional 064 launcher on this PC."""
    original=prepare("R")/EXE
    target=BINS/"cuda064/build/dory.exe"
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original,target)
    assert digest(target)==BINARY
    print("Pinned",BINARY,flush=True)


def stage_review():
    pin()
    for name in dict.fromkeys(["R","D4",selected("agent")]):
        validate(name)
        stage("cuda064",name,WORK/name/EXE)
        exe=path("cuda064",name)
        assert digest(exe)==BINARY and digest(exe.parents[1]/"src/guesser.bin")==record(name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["stage","validate","measure","review","pin"])
    p.add_argument("arm",choices=["reference","text","agent"],nargs="?",default="reference")
    p.add_argument("--control",default="2")
    a=p.parse_args()
    assert a.control.isalnum()
    if a.action=="pin":
        pin()
    elif a.action=="review":
        stage_review()
    else:
        name=selected(a.arm)
        if a.action=="stage":
            print(prepare(name),BINARY,record(name))
        elif a.action=="validate":
            validate(name)
        else:
            from speed import measure
            assert name!="R"
            for key in ("R",name):
                validate(key,check_only=True)
            measure("064"+a.arm,a.control,name,record(name),WORK,BINARY)
