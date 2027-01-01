"""Reconstruct an opt-in 061 prototype and an unchanged control using only pinned local files."""
import argparse
import hashlib
import os
import sys
import json
from pathlib import Path
import shutil
import subprocess as sp

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
ROOT = WT.parents[1]
LAB = ROOT / "build/agent-draft-20270101"
SRC = WT / "windows"


def replace(src, anchor, sub):
    assert src.count(anchor) == 1, anchor
    return src.replace(anchor, sub)


def instrument(src):
    src = replace(src, "    void reset() {",
                  '    #include "prefix.h"\n\n    void reset() {\n        prefix.forget();')
    src = replace(src, "    void read_prompt(const std::vector<int> &prompt) {\n        for (int at = 0, T;",
                  "    void read_prompt(const std::vector<int> &prompt) {\n        for (int at = pos, T;")
    src = replace(src, "            pass(p, at + T == int(prompt.size()));",
                  "            pass(p, at + T == int(prompt.size()));\n            save_chunk(T, left);")
    src = replace(src, "        reset();\n        read_prompt(prompt);",
                  "        if (Chat && prefix.enabled) start_chat(prompt); else reset();\n"
                  "        read_prompt(prompt);\n        prefix.collecting = false;")
    anchor = r'            printf("{\"prefill\": true, \"prompt_tokens\": %zu, \"seconds\": %.9f}\n", prompt.size(), seconds);'
    src = replace(src, anchor,
                  r'            if (prefix.enabled) printf("{\"prefill\": true, \"prompt_tokens\": %zu, \"seconds\": %.9f, '
                  r'\"reused\": %d, \"cache_bytes\": %zu}\n", prompt.size(), seconds, prefix.reused, '
                  r'prefix.pages.size() * prefix.bytes);' + "\n            else " + anchor.lstrip())
    src = replace(src, '    const bool chat = opt["--chat"] == "1";',
                  '    const bool chat = opt["--chat"] == "1";\n'
                  '    if (chat && opt["--prefix_cache"] == "1") engine.enable_prefix();')
    src = replace(src, '        if (chat && op == "chat_generate") {',
                  '        if (engine.prefix.enabled && op == "cache_reset") {\n'
                  '            engine.reset(); puts("{\\"done\\": true}"); fflush(stdout); continue;\n'
                  '        }\n        if (chat && op == "chat_generate") {')
    return src


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build():
    dest = LAB / "engines/prefix"
    src = dest / "src"
    src.mkdir(parents=True, exist_ok=True)
    for rel in ("src/dory.cpp", "src/json.h", "src/shared.h", "src/kernels.cu", "build.cmd"):
        original = sp.check_output(["git", "show", f"725ac13:windows/{rel}"], cwd=ROOT)
        assert (SRC / rel).read_bytes().replace(b"\r\n", b"\n") == original.replace(b"\r\n", b"\n")
        shutil.copyfile(SRC / rel, dest / rel)
    shutil.copyfile(HERE / "prefix.h", src / "prefix.h")
    cpp = src / "dory.cpp"
    cpp.write_text(instrument(cpp.read_text(encoding="utf8")), encoding="utf8")
    sp.run(["cmd.exe", "/d", "/c", "build.cmd"], cwd=dest, check=True, timeout=180)


D029 = ROOT / "windows/asm/derived"
DEVICE = "b995eaecc0e7b7b96a55bcec08d7a6dff0923b3e88c4e39d5489d129a5945a7c"
ASMCOPY = LAB / "asm-cache/windows/asm/derived"


def check_asm():
    sp.run([sys.executable, "-B", "-c",
            "from launch import check_model, MODEL, accepted; check_model(MODEL); print(accepted())"],
           cwd=D029, check=True)
    meta = json.loads((D029 / "build/accepted/D029/identity.json").read_text())
    assert meta["build"]["cubin"] == DEVICE


def build_asm():
    check_asm()
    windows = ASMCOPY.parents[1]
    src = windows / "src"
    src.mkdir(parents=True, exist_ok=True)
    for name in ("dory.cpp", "json.h", "shared.h", "kernels.cu"):
        data = sp.check_output(["git", "show", f"1022f21:windows/src/{name}"], cwd=ROOT)
        (src / name).write_bytes(data)
    cpp = src / "dory.cpp"
    cpp.write_text(instrument(cpp.read_text(encoding="utf8")), encoding="utf8")
    shutil.copyfile(HERE / "prefix.h", src / "prefix.h")
    paths = ["build.cmd", "recover.py"] + [f"src/gpu/{p.name}" for p in sorted((D029 / "src/gpu").glob("*.ptx"))]
    assert len(paths) == 19
    for rel in paths:
        data = sp.check_output(["git","show",f"8d0bd67:windows/asm/derived/{rel}"], cwd=ROOT)
        (ASMCOPY / rel).parent.mkdir(exist_ok=True, parents=True)
        (ASMCOPY / rel).write_bytes(data)
    env = dict(os.environ, ASM_PYTHON=sys.executable)
    sp.run(["cmd.exe","/d","/c","build.cmd"], cwd=ASMCOPY, env=env, check=True, timeout=240)
    assert sha(ASMCOPY / "build/assembled.cubin") == DEVICE
    assert sha(ASMCOPY / "build/linked/dory.2.sm_89.cubin") == DEVICE


def stage(weights, target):
    kind = "prefixasm" if target == "asm" else "prefix"
    folder = LAB / f"engines/{kind}-{weights}"
    if target == "asm":
        check_asm()
        assert sha(ASMCOPY / "build/assembled.cubin") == sha(ASMCOPY / "build/linked/dory.2.sm_89.cubin") == DEVICE
    built = ASMCOPY if target == "asm" else LAB / "engines/prefix"
    for sub, old in (("build/dory.exe", built / "build/dory.exe"),
                     ("src/guesser.bin", LAB / f"engines/{target}-{weights}/src/guesser.bin")):
        new = folder / sub
        new.parent.mkdir(parents=True, exist_ok=True)
        if not new.exists():
            shutil.copyfile(old, new)
        assert sha(new) == sha(old)
    meta = dict(engine=kind, weights=weights, exe=sha(folder / "build/dory.exe"), net=sha(folder / "src/guesser.bin"))
    print(json.dumps(meta))
    (folder / "identity.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--target",default="cuda",choices=["cuda","asm"])
    p.add_argument("weights", nargs="+")
    args = p.parse_args()
    if args.build:
        build_asm() if args.target == "asm" else build()
    for name in args.weights:
        stage(name, args.target)
