"""Stage a separate copy of CUDA 061, CUDA 064 or ASM D029 and verify it before launch."""
import argparse
import json
import subprocess as sp
import sys
from lab import RUNS, ROOT, WT, digest
from stage import (ASM, BINS, BUNDLED, MODEL, PREFIX, WEIGHTS, build,
                   check_asm, path, resolve_weights, stage)

D4 = "1861f74a66463734a5e36da139567423e43c8b84a7adfbfe549f79b3deadcad7"
I4 = "46aa66609ff534a91a9f058efc62b3d4b355014dc8dc96913d118c47ab9651ab"
CACHE = WT / "windows/agentic-prefix"
WEIGHTS["D4"] = (RUNS / "D4.bin", D4)
WEIGHTS["I4"] = (RUNS / "I4.bin", I4)


def select_weights(target, requested):
    if requested != "bundled":
        return requested
    return BUNDLED[target]


def verify_model():
    sp.run([sys.executable, "-B", "-c", "from test_formats import check_model; "
            "from pathlib import Path; import sys; check_model(Path(sys.argv[1]))", str(MODEL)], cwd=ASM, check=True)


def prepare(target, prefix, name):
    resolve_weights(name)
    if target != "asm":
        old = BINS / target / "build/dory.exe"
        if not old.exists():
            old = build(target)
    else:
        old = check_asm()
    stage(target, name, old)
    if prefix:
        cmd = [sys.executable, "-B", str(CACHE / "build.py"), "--target", target]
        if target != "asm":
            built = BINS / PREFIX[target] / "build/dory.exe"
        else:
            built = BINS.parent / "asm-cache/windows/asm/derived/build/dory.exe"
        if not built.exists():
            cmd.append("--build")
        sp.run(cmd + [name], check=True, cwd=CACHE)


def verify(target, prefix, name):
    variant = PREFIX[target] if prefix else target
    exe = path(variant, name)
    net = exe.parents[1] / "src/guesser.bin"
    meta = json.loads((exe.parents[1] / "identity.json").read_text())
    if meta["engine"] != variant or meta["weights"] != name or digest(exe) != meta["exe"]:
        raise ValueError("Unexpected study executable")
    if digest(net) != WEIGHTS[name][1] or meta["net"] != WEIGHTS[name][1]:
        raise ValueError(f"Wrong {name} export")
    if target == "asm":
        original = check_asm()
        if not prefix and digest(exe) != digest(original):
            raise ValueError("Changed D029 binary")
        if prefix:
            raw = BINS.parent / "asm-cache/windows/asm/derived/build"
            if digest(raw / "linked/dory.2.sm_89.cubin") != "b995eaecc0e7b7b96a55bcec08d7a6dff0923b3e88c4e39d5489d129a5945a7c":
                raise ValueError("Changed D029 device program")
            if digest(raw / "dory.exe") != digest(exe):
                raise ValueError("Changed D029 cache host")
    else:
        verify_model()
        built = BINS / variant / "build/dory.exe"
        if digest(exe) != digest(built):
            raise ValueError("Changed CUDA executable")
    return exe


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--engine", required=True, choices=list(BUNDLED))
    p.add_argument("--prefix-cache", action="store_true")
    p.add_argument("--weights", choices=("bundled", "D4", "I4", "R"), default="D4",
                   help="bundled uses the original 061, 064 or D029 drafter. D4 and I4 require local exports.")
    p.add_argument("--prepare", action="store_true", help="stage into the lab and exit without starting inference")
    p.add_argument("--check", action="store_true", help="verify staged files only")
    a = p.parse_args()
    name = select_weights(a.engine, a.weights)
    if a.prepare:
        prepare(a.engine, a.prefix_cache, name)
    exe = verify(a.engine, a.prefix_cache, name)
    if a.prepare or a.check:
        print(name, "ready", exe)
    else:
        # Interactive use is a new owner-started session, outside the timed training runner.
        status = sp.check_output(["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.free",
                                  "--format=csv,noheader,nounits"], text=True).strip()
        gpu, temp, busy, free = status.split(",")
        if "4070" not in gpu or float(temp) >= 60 or float(busy) > 15 or int(free) < 6600:
            raise RuntimeError(f"Study GPU not ready ({status})")
        args = [str(exe), "--model", str(MODEL), "--loops", "2", "--ctx", "4096", "--chat", "1"]
        if a.prefix_cache:
            args.extend(["--prefix_cache", "1"])
        raise SystemExit(sp.call(args, cwd=ROOT))
