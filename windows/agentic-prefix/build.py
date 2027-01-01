"""Reconstruct an opt-in 061 prototype and an unchanged control using only pinned local files."""
import argparse
import hashlib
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


def stage(weights):
    folder = LAB / f"engines/prefix-{weights}"
    for sub, old in (("build/dory.exe", LAB / "engines/prefix/build/dory.exe"),
                     ("src/guesser.bin", LAB / f"engines/cuda-{weights}/src/guesser.bin")):
        new = folder / sub
        new.parent.mkdir(parents=True, exist_ok=True)
        if not new.exists():
            shutil.copyfile(old, new)
        assert sha(new) == sha(old)
    meta = dict(engine="prefix", weights=weights, exe=sha(folder / "build/dory.exe"), net=sha(folder / "src/guesser.bin"))
    print(json.dumps(meta))
    (folder / "identity.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("weights", nargs="+")
    args = p.parse_args()
    if args.build:
        build()
    for name in args.weights:
        stage(name)
