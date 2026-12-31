"""D029 development microbenchmark. Only four-row 12288x3072 up projections."""
import ctypes as c
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys

import numpy as np
from evaluate import (BUILD, HERE, MODEL, NOTES, check, digest, exclusive, git,
                      records, session_check, sha, timestamp)
from baseline import write_once
from lab_driver import Device, Q, U
from recover import assembly
from test_formats import check_model

ROW, COL = 12288, 3072
ENTRY = "_Z3runILi4ELb0EEvPK2Opii4PassPjj"
MODES = ("original", "interleaved", "packed")
DEST = BUILD / "scale-reader"


def inputs(fmt):
    for path in sorted(MODEL.glob("model-*.safetensors")):
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))

        def read(key):
            a, b = header[key]["data_offsets"]
            return np.memmap(path, "u1", "r", 8+size+a, (b-a,))

        for k, spec in sorted(header.items()):
            if not k.startswith("model.layers.") or not k.endswith(".mixer.up_proj.weight"):
                continue
            if spec["dtype"] != ("U8", "F8_E4M3")[fmt]:
                continue
            w, s = read(k), read(k+"_scale")
            scale = 1.0 if fmt else float(read(k+"_scale_2").view("<f4")[0])
            check(w.size == ROW*COL//(1 if fmt else 2), "Wrong columns")
            yield k, w, s.reshape(ROW, COL//(32 if fmt else 16)), scale


def packed(s, fmt):
    inter = s.reshape(ROW//4, 4, -1).transpose(0, 2, 1).copy()
    if fmt:
        check(s.min() >= 112 and s.max() <= 118, "Unexpected MX scale")
        base = np.uint32(112)
        bits = 4
    else:
        base = s.min(axis=1).reshape(-1, 1, 4)
        bits = 6
    diffs = inter.astype(np.uint32) - base
    check(diffs.max() < (1 << bits), "Scale overflow")
    shifts = np.arange(4, dtype=np.uint32) * bits
    word = np.bitwise_or.reduce(diffs << shifts, axis=2)
    out = word.astype("<u2").view("u1").ravel()
    if not fmt:
        out = np.concatenate([base.ravel(), out, (word >> 16).astype("u1").ravel()])
    raw = out if fmt else out[ROW:ROW+2*word.size]
    values = raw.view("<u2").astype(np.uint32)
    if not fmt:
        values |= out[ROW+2*word.size:].astype(np.uint32) << 16
        base = out[:ROW].reshape(-1, 1, 4)
    decoded = (values.reshape(*word.shape, 1) >> shifts) & ((1 << bits)-1)
    check(np.array_equal(decoded + base, inter), "Packed scale mismatch")
    return (s, inter, out)


def variant(body, mode):
    """Replace only scale reads by data layout. No changes to sums, conversion or postprocessing."""
    if mode == "original":
        return body
    begin = body.index(".visible .entry " + ENTRY + "(")
    stop = body.index("\n}", begin)
    section = body[begin:stop]
    for fmt, group, column, pointer, registers in (
        (0, "%r424", "%r2737", "%rd426", (2743,2750,2757,2764)),
        (1, "%r388", "%r2455", "%rd382", (2465,2476,2487,2498))):
        code = []
        if fmt:
            code += [f"shr.u32 %col4, {column}, 2;", f"mad.lo.u32 %ix4, {group}, 96, %col4;"]
        else:
            code += [f"mad.lo.u32 %ix4, {group}, 192, {column};"]
        if mode == "interleaved":
            bits = 8
            code += ["mul.wide.u32 %off4, %ix4, 4;", f"add.s64 %s4, {pointer}, %off4;",
                     "ld.u32 %word4, [%s4];"]
        elif fmt:
            bits = 4
            code += ["mul.wide.u32 %off4, %ix4, 2;", f"add.s64 %s4, {pointer}, %off4;",
                     "ld.u16 %word4, [%s4];"]
        else:
            bits = 6
            code += [f"mul.wide.u32 %off4, {group}, 4;", f"add.s64 %s4, {pointer}, %off4;",
                     "ld.u32 %bases, [%s4];",
                     "mul.wide.u32 %off4, %ix4, 2;", f"add.s64 %s4, {pointer}, %off4;",
                     "ld.u16 %word4, [%s4+12288];",
                     "cvt.u64.u32 %off4, %ix4;", f"add.s64 %s4, {pointer}, %off4;",
                     "ld.u8 %upper, [%s4+1191936];",
                     "shl.b32 %upper, %upper, 16;", "or.b32 %word4, %word4, %upper;"]
        for i, dst in enumerate(registers):
            lines = (code if i == 0 else []) + [f"bfe.u32 %r{dst}, %word4, {i*bits}, {bits};"]
            if bits == 6:
                lines += [f"bfe.u32 %low, %bases, {8*i}, 8;", f"add.u32 %r{dst}, %r{dst}, %low;"]
            elif bits == 4:
                lines += [f"add.u32 %r{dst}, %r{dst}, 112;"]
            section, n = re.subn(r"\tld\.u8\s+%r"+str(dst)+r", \[%rd\d+\];", "\t"+"\n\t".join(lines), section)
            check(n == 1, "Wrong D029 scale operand")
    regs = "\t.reg .b32 %col4, %ix4, %word4, %bases, %upper, %low;\n\t.reg .b64 %off4, %s4;\n"
    return body[:begin] + section.replace("\t.reg .pred", regs+"\t.reg .pred", 1) + body[stop:]


def compile_study():
    record = next(r for r in records() if r["id"] == "D029" and r["verdict"] == "merge")
    src = assembly()
    check(sha(src) == record["build"]["assembly"], "Use frozen D029 checkout")
    DEST.mkdir(parents=True, exist_ok=True)
    tool = Path(os.environ["CUDA_PATH"]) / "bin/ptxas.exe"
    paths, meta = {}, {}
    for mode in MODES:
        ptx = DEST / (mode+".ptx")
        cubin = DEST / (mode+".cubin")
        ptx.write_bytes(variant(src.decode().replace("\r\n", "\n"), mode).replace("\n", "\r\n").encode())
        subprocess.run([tool, "-arch=sm_89", "-m64", ptx, "-o", cubin], check=True)
        paths[mode] = cubin
        meta[mode] = digest(cubin)
    check(meta["original"] == record["build"]["cubin"], "055-derived control not reproduced")
    return paths, meta


def measure(fmt, paths):
    count = (17, 6)[fmt]
    gen = np.random.default_rng(1234)
    with Device() as dev:
        functions = [dev.kernel(paths[m], ENTRY, 512) for m in MODES]
        start, end = dev.event(), dev.event()
        # Op, Pass and stride sizes are those of windows/src/shared.h at 055.
        blocks = [bytearray((count+1)*176) for _ in MODES]
        dims = (count, 4, ROW)
        outputs = [dev.array(np.full(dims, np.nan, np.float32)) for _ in MODES]
        names, sizes = [], [0]*len(MODES)
        for i, (key,w,s,scale) in enumerate(inputs(fmt)):
            names.append(key)
            weights = dev.array(w)
            feats = dev.array(gen.standard_normal((4, COL), dtype=np.float32))
            for k, layout in enumerate(packed(s, fmt)):
                factors = dev.array(layout)
                sizes[k] += w.nbytes+layout.nbytes
                op = blocks[k]
                a = i*176
                struct.pack_into("<II4B4IfI", op,a,2,fmt,1,0,0,0,ROW,COL,COL,ROW,scale,int(s.max()))
                struct.pack_into("<3Q", op,a+40,weights,factors,feats)
                struct.pack_into("<Q", op,a+104,outputs[k]+i*4*ROW*4)
                struct.pack_into("<3f", op,a+144,1.,0.,1.)
        check(len(names) == count, "Missing up projections")
        args = []
        for b in blocks:
            ops = dev.array(np.frombuffer(b, "u1"))
            count_ptr = dev.array(np.zeros(1, "u4"))
            params = c.create_string_buffer(304)
            struct.pack_into("<I", params, 0, 4)
            args.append([Q(ops), U(0), U(count), params, Q(count_ptr), U(0)])

        def sweep(k,n):
            return dev.timed(functions[k],512,args[k],n,46*(count-1),start,end)

        def verify():
            ref = dev.download(outputs[0],dims)
            check(np.isfinite(ref).all() and (np.count_nonzero(ref,axis=(1,2)) > 0).all(), "Bad control")
            for k in range(1,len(MODES)):
                val = dev.download(outputs[k],dims)
                wrong = int(np.count_nonzero(val.view("u4") != ref.view("u4")))
                check(wrong == 0, f"{MODES[k]} mismatched {wrong} outputs")
            for a in args:
                check(dev.download(a[4].value, (1,), "u4")[0] == a[5].value, "Grid counter")
            return sha(ref.tobytes())

        for k in range(len(MODES)):
            sweep(k, 1)
        identity = verify()
        print("Checked", names[0], count, identity, flush=True)
        for k in range(len(MODES)):
            sweep(k, 8)
        times = {mode: [] for mode in MODES}
        for r in range(18):
            for k in ((r+j*(1 if r%2 else -1))%3 for j in range(3)):
                times[MODES[k]].append(sweep(k,32))
        check(verify() == identity, "Nonrepeatable output")
        stats = {}
        for k, mode in enumerate(MODES):
            v = times[mode]
            med = statistics.median(v)
            ratios = [x/y for x,y in zip(times["original"],v)]
            stats[mode] = dict(us=med, min_us=min(v), max_us=max(v), bytes=sizes[k],
                               GB_s=sizes[k]/med/1000, ratio=statistics.median(ratios),
                               wins=sum(x>1 for x in ratios))
        print(stats, flush=True)
        return dict(tensors=names, results=stats, output_sha256=identity, floats=int(np.prod(dims)),
                    wrong=0, samples_us=times)


def main():
    check_model(MODEL)
    paths, meta = compile_study()
    if sys.argv[1:] == ["--compile"]:
        print(meta)
        return
    j = session_check()
    dest = NOTES / "scale-reader.json"
    check(not dest.exists(), "Already measured")
    data = dict(revision=git(HERE,"rev-parse","HEAD"), start=timestamp(), modules=meta)
    with exclusive(j):
        for i, kind in enumerate(("NVFP4", "MXFP8")):
            j.cool_down()
            data[kind] = measure(i,paths)
    data["end"] = timestamp()
    write_once(dest, data)


if __name__ == "__main__":
    main()
