"""Stage or run a private D4 copy of either engine. Never replace a deployed file."""
import argparse
import json
import subprocess as sp
import sys
from lab import RUNS, ROOT, digest
from stage import ASM, BINS, MODEL, WEIGHTS, build, check_asm, path, stage

D4 = "1861f74a66463734a5e36da139567423e43c8b84a7adfbfe549f79b3deadcad7"
CACHE = ROOT / "worktrees/win-agentic-prefix/windows/agentic-prefix"


def verify_model():
    sp.run([sys.executable, "-B", "-c", "from test_formats import check_model; "
            "from pathlib import Path; import sys; check_model(Path(sys.argv[1]))", str(MODEL)], cwd=ASM, check=True)


def prepare(target, prefix):
    WEIGHTS["D4"] = (RUNS / "D4.bin", D4)
    assert digest(WEIGHTS["D4"][0]) == D4
    if target == "cuda":
        old = BINS / "cuda/build/dory.exe"
        if not old.exists():
            old = build("cuda")
    else:
        old = check_asm()
    stage(target, "D4", old)
    if prefix:
        cmd = [sys.executable, "-B", str(CACHE / "build.py"), "--target", target]
        if target == "cuda":
            built = BINS / "prefix/build/dory.exe"
        else:
            built = BINS.parent / "asm-cache/windows/asm/derived/build/dory.exe"
        if not built.exists():
            cmd.append("--build")
        sp.run(cmd + ["D4"], check=True, cwd=CACHE)


def verify(target, prefix):
    variant = ("prefixasm" if target == "asm" else "prefix") if prefix else target
    exe = path(variant, "D4")
    net = exe.parents[1] / "src/guesser.bin"
    meta = json.loads((exe.parents[1] / "identity.json").read_text())
    if meta["engine"] != variant or meta["weights"] != "D4" or digest(exe) != meta["exe"]:
        raise ValueError("Unexpected study executable")
    if digest(net) != D4 or digest(RUNS / "D4.bin") != D4:
        raise ValueError("Wrong D4 export")
    if target == "asm":
        # Run the accepted identity and model checks without mixing their stdout with the chat stream.
        sp.run([sys.executable, "-B", "-c", "from launch import accepted, MODEL, check_model; check_model(MODEL); accepted()"],
               cwd=ASM, check=True)
        if not prefix and digest(exe) != "40dadf6e826fb61ce0cd346ccf8233999beb6c784fc13364af3bf17972e547eb":
            raise ValueError("Changed D029 binary")
        if prefix:
            raw = BINS.parent / "asm-cache/windows/asm/derived/build"
            if digest(raw / "linked/dory.2.sm_89.cubin") != "b995eaecc0e7b7b96a55bcec08d7a6dff0923b3e88c4e39d5489d129a5945a7c":
                raise ValueError("Changed D029 device program")
            if digest(raw / "dory.exe") != digest(exe):
                raise ValueError("Changed D029 cache host")
    else:
        verify_model()
        built = BINS / ("prefix" if prefix else "cuda") / "build/dory.exe"
        if digest(exe) != digest(built):
            raise ValueError("Changed CUDA executable")
    return exe


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--engine", required=True, choices=["cuda", "asm"])
    p.add_argument("--prefix-cache", action="store_true")
    p.add_argument("--prepare", action="store_true", help="stage into the lab and exit without starting inference")
    p.add_argument("--check", action="store_true", help="verify staged files only")
    a = p.parse_args()
    if a.prepare:
        prepare(a.engine, a.prefix_cache)
    exe = verify(a.engine, a.prefix_cache)
    if a.prepare or a.check:
        print("D4 ready", exe)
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
