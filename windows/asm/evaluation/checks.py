"""Shared qualification checks. Only the independent Windows assembly line uses these."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import threading

from lab import (BUILD, CONTROL, ENGINE_FILES, HERE, MODEL, ROOT, REV, SEVEN, check,
                 digest, exclusive, git, judge, quality, stage)


def compiled(build=BUILD):
    """Check the actual entry points, imports and resource usage."""
    dlls = re.findall(r"^\s+(\S+\.dll)\s*$", (build / "dory.imports").read_text(), re.M | re.I)
    check(dlls == ["KERNEL32.dll", "nvcuda.dll"], dlls)
    exe = (build / "dory.exe").read_bytes()
    check(set(re.findall(rb"[\w.]+\.cubin", exe)) == {b"pipeline.cubin", b"prepare.cubin"},
          "Unexpected embedded module names")
    cuda = Path(os.environ["CUDA_PATH"]) / "bin"
    report = {}
    for name, names in (("pipeline", {"pipeline"}), ("prepare", {"pack_head", "sizes", "turn"})):
        path = build / (name + ".cubin")
        usage = subprocess.check_output([cuda / "cuobjdump.exe", "--dump-resource-usage", path],
                                        text=True)
        found = re.findall(r"Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+)", usage)
        check({r[0] for r in found} == names, f"Unexpected kernels {found}")
        for key, regs, stack, shared in found:
            report[key] = dict(registers=int(regs), stack=int(stack), shared=int(shared))
        sass = subprocess.check_output([cuda / "cuobjdump.exe", "-sass", path])
        report[name + "_sass"] = dict(instructions=len(re.findall(rb"/\*[0-9a-f]+\*/", sass)),
                                      hmmas=sass.count(b"HMMA."), fmas=sass.count(b"FFMA"))
    return dict(files={n: digest(build / n) for n in ENGINE_FILES}, imports=dlls, resource=report)


def build_at(folder=HERE, tests=False):
    build = folder / "build"
    build.mkdir(exist_ok=True)
    with (build / "assemble.log").open("wb") as log:
        subprocess.run(["cmd.exe", "/d", "/c", "build.cmd"] + (["tests"] if tests else []),
                       cwd=folder, env=dict(os.environ, ASM_PYTHON=sys.executable),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    report = compiled(build)
    report["ptxas"] = [line for line in (build / "assemble.log").read_text().splitlines()
                       if "spill stores" in line][0].strip()
    return report


@contextmanager
def engine(j, tree):
    e = j.Engine(tree)
    try:
        yield e
    finally:
        e.close()


def headroom(j, tree):
    """No timed samples in this process. PDH does not count RAM like nvidia-smi."""
    items = json.loads((ROOT / "build/fresh.json").read_text())
    prompt = (sum(items, [])*8)[:3968]
    check(len(prompt) == 3968, "Incomplete development pool")
    with engine(j, CONTROL) as ctl:
        reference = ctl.generate(prompt, 128)[0]
    peaks = dict(dedicated=0, shared=0, host=0, free_mib=10**6, samples=0, max_temp=0)
    with engine(j, tree) as e:
        pid = e.p.pid
        e.generate(j.prompts()["warmup"], 8)
        j.trim(pid)
        e.generate(j.prompts()["warmup"], 8)
        done = threading.Event()
        errors = []

        def sample():
            try:
                while not done.is_set():
                    for kind in ("Dedicated", "Shared"):
                        peaks[kind.lower()] = max(peaks[kind.lower()], j.gpu_bytes(pid, kind))
                    peaks["host"] = max(peaks["host"], j.host_bytes(pid))
                    temp, free = j.gpu("temperature.gpu", "memory.free")
                    peaks["free_mib"] = min(peaks["free_mib"], free)
                    peaks["max_temp"] = max(peaks["max_temp"], temp)
                    peaks["samples"] += 1
                    done.wait(0.15)
            except Exception as exc:
                errors.append(exc)

        watch = threading.Thread(target=sample)
        watch.start()
        try:
            actual = e.generate(prompt, 128)[0]
        finally:
            done.set()
            watch.join()
        check(not errors and peaks["samples"] and peaks["dedicated"], (errors, peaks))
        check(actual == reference and len(actual) == 128, "Full-context mismatch")
        check(peaks["free_mib"] > 3000, "Insufficient desktop headroom")
        peaks["full_context"] = "3968+128"
        peaks["shared"] = max(peaks["shared"], j.gpu_bytes(pid, "Shared"))
        peaks["dedicated"] = max(peaks["dedicated"], j.gpu_bytes(pid, "Dedicated"))
        return peaks


def identity():
    cuda = Path(os.environ["CUDA_PATH"]) / "bin"
    vc = Path("C:/Program Files/Microsoft Visual Studio/2022/Community/VC")
    ver = (vc / "Auxiliary/Build/Microsoft.VCToolsVersion.default.txt").read_text().strip()
    tools = vc / "Tools/MSVC" / ver / "bin/Hostx64/x64"
    return dict(control=REV, seven_all=SEVEN, control_exe=digest(CONTROL / "windows/build/dory.exe"),
                msvc=ver, tools={f: digest(tools / f) for f in ("ml64.exe", "link.exe", "lib.exe")},
                model={p.name: digest(p) for p in [MODEL / "config.json", *sorted(MODEL.glob("*.safetensors"))]},
                golden=digest(ROOT / "windows/bench/golden/logits.f32"),
                prompts=digest(ROOT / "bench/prompts.json"), config=digest(ROOT / "windows/bench/config.json"),
                development=digest(ROOT / "build/fresh.json"),
                gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                             "--format=csv,noheader"], text=True).strip(),
                ptxas=subprocess.check_output([cuda / "ptxas.exe", "--version"], text=True).strip(),
                python=sys.version.split()[0])


if __name__ == "__main__":
    print(json.dumps(compiled(), indent=2), flush=True)
    if "--memory" in sys.argv:
        j = judge()
        with exclusive(j), stage() as tree:
            print(headroom(j, tree))
