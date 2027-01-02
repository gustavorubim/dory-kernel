"""Create clean and instrumented research copies without changing either accepted engine."""
import argparse
import hashlib
import json
import shutil
import subprocess as sp
import sys
from lab import LAB, HERE, ROOT, WT, ARENA, RUNS, BUILD, digest

ASM = ROOT / "windows/asm/derived"
SOURCE = WT / "windows"
MODEL = ROOT / "models/Dory2.0-4B-NVFP4"
BINS = LAB / "engines"
REVISIONS = {"cuda": "725ac13", "cuda064": "d43c6dd"}
BUNDLED = {"cuda": "M", "cuda064": "R", "asm": "S"}
PREFIX = {"cuda": "prefix", "cuda064": "prefix064", "asm": "prefixasm"}
WEIGHTS = {
    "R": (ARENA / "again2.bin", "aff948431aeb207cb0737312c8e8ad01c81ba86ff9d64ed44b56f9a739282ac0"),
    "M": (SOURCE / "src/guesser.bin", "b883480ed334db5abc396dfde82a30018dbb35c2bc7a241dbc26e8dc5c6da681"),
    "S": (ASM / "build/accepted/D029/src/guesser.bin", "e52f2ad260de0cdae0a2a26d57bf4d5aA15209c4eed95949cd1cf866c881c834".lower()),
}


def resolve_weights(name):
    """Select by digest. Older CUDA launchers must not silently follow updates to main."""
    weights, expected = WEIGHTS.get(name, (RUNS / f"{name}.bin", None))
    if name in ("M", "R"):
        for local in (weights, SOURCE / "src/guesser.bin"):
            if local.is_file() and digest(local) == expected:
                return local, expected
        rev = REVISIONS["cuda" if name == "M" else "cuda064"]
        weights = LAB / rev / "guesser.bin"
        if not weights.exists():
            data = sp.check_output(["git", "show", f"{rev}:windows/src/guesser.bin"], cwd=ROOT)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected original drafter in {rev}")
            weights.parent.mkdir(exist_ok=True, parents=True)
            with weights.open("xb") as f:
                f.write(data)
    if not weights.is_file():
        raise FileNotFoundError(f"Missing {name} at {weights}. See README.md for prerequisites.")
    if expected and digest(weights) != expected:
        raise ValueError(f"Unverified {name} export")
    return weights, expected


def replace(src, before, after):
    if src.count(before) != 1:
        raise ValueError(before)
    return src.replace(before, after)


def instrument(src):
    src = replace(src, "    Pass previous{};", '    #include "study_buffer.h"\n    Pass previous{};')
    src = replace(src, "        record();", "        study_init();\n        record();")
    src = replace(src, "            Op &op = add(SHOW, state, nullptr);",
                  "            if (capture) add(NORM, state, shadow + depth * CHUNK * WIDTH).mul = mul;\n"
                  "            Op &op = add(SHOW, state, nullptr);")
    src = replace(src, "            pass(p, at + T == int(prompt.size()));",
                  "            pass(p, at + T == int(prompt.size()));\n"
                  "            study_take(p, &prompt[at], at + T == int(prompt.size()));")
    src = replace(src, "        read_prompt(prompt);",
                  "        study_start(int(prompt.size()));\n        read_prompt(prompt);")
    src = replace(src, "            if (n == 0 || stopped) print_words();",
                  "            if (n == 0 || stopped) { print_words(); study_store(text); }")
    src = replace(src, "            draft(text, right, std::min({n, ctx - pos, int(FEW)}) - 1, ids);",
                  "            choices = origin = 0; first_neural = -1; first_chance = 0;\n"
                  "            begun = Clock::now();\n"
                  "            if (!single) draft(text, right, std::min({n, ctx - pos, int(FEW)}) - 1, ids);\n"
                  "            drafted = Clock::now();")
    src = replace(src, "            pass(p, true);\n            if (profile) add_times(T, 0, ready);",
                  "            pass(p, true);\n            study_pass(p, ids);\n"
                  "            study_take(p, ids.data(), true);\n            if (profile) add_times(T, 0, ready);")
    src = replace(src, "        std::vector<int> pick;",
                  "        choices = count; first_neural = words[0]; first_chance = sure[0];\n"
                  "        std::vector<int> pick;")
    src = replace(src, "                    most = gain;",
                  "                    origin = guess == words ? 1 : 2;\n                    most = gain;")
    return src


def check_asm():
    sp.run([sys.executable, "-B", str(HERE / "verify_asm.py")], check=True)
    return ASM / "build/accepted/D029/build/dory.exe"


def build(engine):
    dest = BINS / engine
    if engine == "asm":
        return check_asm()
    rev = REVISIONS["cuda" if engine == "trace" else engine]
    src = dest / "src"
    src.mkdir(exist_ok=True, parents=True)
    for name in ("shared.h", "json.h", "kernels.cu", "dory.cpp"):
        original = sp.check_output(["git", "show", f"{rev}:windows/src/{name}"], cwd=ROOT)
        (src / name).write_bytes(original)
    if engine == "trace":
        shutil.copyfile(HERE / "study_buffer.h", src / "study_buffer.h")
        cpp = src / "dory.cpp"
        cpp.write_text(instrument(cpp.read_text(encoding="utf8")), encoding="utf8")
    (dest / "build.cmd").write_bytes(sp.check_output(["git","show",f"{rev}:windows/build.cmd"], cwd=ROOT))
    sp.run(["cmd.exe", "/d", "/c", "build.cmd"], cwd=dest, check=True, timeout=180)
    return dest / "build/dory.exe"


def path(engine, name):
    return BINS / (engine + "-" + name) / "build/dory.exe"


def stage(engine, name, original=None):
    if original is None:
        original = check_asm() if engine == "asm" else BINS / engine / "build/dory.exe"
    weights, _ = resolve_weights(name)
    exe = path(engine, name)
    net = exe.parents[1] / "src/guesser.bin"
    for old, new in ((original, exe), (weights, net)):
        if not new.exists():
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old, new)
        assert digest(old) == digest(new), new
    identity = dict(engine=engine, weights=name, exe=digest(exe), net=digest(net))
    (exe.parents[1] / "identity.json").write_text(json.dumps(identity, indent=2))
    print(engine, name, identity["exe"][:12], identity["net"][:12], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=[*BUNDLED, "trace"])
    p.add_argument("names", nargs="+")
    p.add_argument("--build", action="store_true")
    a = p.parse_args()
    original = build(a.engine) if a.build else None
    for name in a.names:
        stage(a.engine, name, original)
