"""Split the local 055 binary's PTX. NVCC supplies whitespace/comments only."""
from pathlib import Path
import hashlib
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
SRC = HERE / "src/gpu"
EXE = "6933ff74ec6ddb4d52a578cdab30001df95e28094f2d54288873b945344a5550"
CUBIN = "5d52980ed4b559a25f6a2b4621dbcfdfe67d263849e9bc7c352e84e9cab861f0"
NAMES = ["header", "tile_nvfp4_down", "tile_mxfp8_down", "tile_nvfp4", "tile_mxfp8",
         "resume", "head_1", "head_4", "head_8", "head_prompt", "body_1", "body_4",
         "body_8", "body_prompt", "turn_weights", "largest_block", "round_rows"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sections(exe):
    image = exe.read_bytes()
    header = struct.unpack_from("<I", image, 60)[0]
    count = struct.unpack_from("<H", image, header+6)[0]
    start = header+24+struct.unpack_from("<H", image, header+20)[0]
    result = {}
    for i in range(count):
        name, _, _, n, offset = struct.unpack_from("<8s4I", image, start+40*i)
        result[name.rstrip(b"\x00").decode()] = image[offset:offset+n]
    return result


def restore(raw, style):
    # cuobjdump on Windows adds CRs and removes tabs and source annotations.
    # Token values must come from the binary. A disagreement is fatal.
    lines = raw.replace(b"\r", b"").splitlines()
    model = style.splitlines()
    check(len(lines) == len(model), "Different compiler listing length")
    for i, (line, original) in enumerate(zip(lines, model)):
        code, sep, comment = original.partition(b"//")
        check(line.split() == code.split(), f"Different extracted instruction on line {i+1}")
        tokens = iter(line.split())
        restored = re.sub(rb"\S+", lambda m: next(tokens), code)
        yield (restored + sep + comment).rstrip()


def split(control):
    check(sha(control.read_bytes()) == EXE, "Expected pinned 055 executable")
    extracted = BUILD / "extract"
    extracted.mkdir(exist_ok=True)
    for option in ("-xptx", "-xelf"):
        subprocess.run(["cuobjdump.exe", option, "all", str(control)], cwd=extracted, check=True)
    check(sha((extracted / "dory.2.sm_89.cubin").read_bytes()) == CUBIN, "Different cubin")
    source = list(restore((extracted / "dory.1.sm_89.ptx").read_bytes(),
                          (BUILD / "kernels.ptx").read_bytes()))
    starts = [0]
    for i, s in enumerate(source):
        if s.startswith((b".func ", b".visible .entry ")):
            starts.append(i-1 if source[i-1].strip().startswith(b"// .globl") else i)
    check(len(starts) == len(NAMES), "Function count changed")
    SRC.mkdir(parents=True, exist_ok=False)
    for name, lo, hi in zip(NAMES, starts, starts[1:]+[len(source)], strict=True):
        text = b"\n".join(source[lo:hi]).rstrip()+b"\n"
        (SRC / (name+".ptx")).write_bytes(text)
        print(f"{name:<24} {hi-lo:>6} lines")
    check(assembly() == (BUILD / "kernels.ptx").read_bytes(), "Round trip mismatch")


def assembly():
    chunks = []
    for name in NAMES:
        data = (SRC / (name+".ptx")).read_bytes().replace(b"\r", b"")
        # Restore NVVM's original layout so packaged PTX is also byte identical.
        if name == "body_prompt":
            data = re.sub(rb"(?m)^(\t(?:call\.uni|_Z5tiles\w+,|param0,))$", rb"\1 ", data)
        chunks.append(data)
    chunks[0] += b"\n"
    chunks[-1] += b"\n"
    return b"".join(chunks).replace(b"\n", b"\r\n")


def listings():
    out = BUILD / "host"
    out.mkdir(exist_ok=True)
    for unit in ("dory", "kernels.cudafe1"):
        text = (BUILD / (unit+".asm")).read_text(errors="replace")
        for m in re.finditer(r"^(\S+) PROC\s*; (Engine::\w+(?:<\d>)?|launch|round_head|turn)\b[^\n]*\n.*?^\1 ENDP[^\n]*", text, re.M|re.S):
            name = re.sub(r"[^A-Za-z0-9_]+", "_", m[2]).strip("_")
            path = out / (name + "-" + sha(m[1].encode())[:8]+".asm")
            path.write_text("; MSVC /FA inspection listing. Original host object linked.\n"+m[0]+"\n")


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split(Path(sys.argv[2]).resolve())
    elif sys.argv[1] == "join":
        (BUILD / "assembled.ptx").write_bytes(assembly())
        listings()
    elif sys.argv[1] == "verify":
        packed = (BUILD / "assembled.fatbin").read_bytes()
        check(packed in sections(BUILD / "dory.exe")[".nv_fatb"], "Stale host registration")
        linked = BUILD / "linked"
        linked.mkdir(exist_ok=True)
        subprocess.run(["cuobjdump.exe", "-xelf", "all", str(BUILD / "dory.exe")],
                       cwd=linked, check=True)
        native = (BUILD / "assembled.cubin").read_bytes()
        check(native == (linked / "dory.2.sm_89.cubin").read_bytes(), "Stale linked kernel image")
        print("Linked sm_89 cubin", sha(native))
    else:
        raise SystemExit("Use split CONTROL_EXE, join or verify")
