"""asmdeep.py LAYERS NAME GUESSER.bin [EXTRA=VALUE...] : the assembly engine D029 for a drafter with another number of layers.
Everything the assembly line improved (body_1, body_4, body_8 and the tiles) stays. Only the drafter's own kernels, which it never touched,
are compiled again for the new number of layers: resume, head_* and body_prompt. The one edit in head_* (D003, streaming reads) is carried over by carry.py."""
import sys, shutil, pathlib, subprocess, os, carry
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; W=R/"worktrees/win-asm-055-best"; layers,name,net=int(sys.argv[1]),sys.argv[2],sys.argv[3]
T=H/name/"windows"; D=T/"asm/derived"; NAMES=["header","tile_nvfp4_down","tile_mxfp8_down","tile_nvfp4","tile_mxfp8","resume","head_1","head_4","head_8","head_prompt","body_1","body_4","body_8","body_prompt","turn_weights","largest_block","round_rows"]
MINE=("resume","head_1","head_4","head_8","head_prompt","body_prompt")
shutil.rmtree(T,ignore_errors=True); (T/"src").mkdir(parents=True); (T/"build").mkdir(); (D/"src").mkdir(parents=True)
show=lambda p: subprocess.run(["git","-C",str(R),"show",p],capture_output=True,check=True).stdout
for f in ("kernels.cu","dory.cpp","json.h","shared.h"): (T/"src"/f).write_bytes(show(f"1022f21:windows/src/{f}"))
s=(T/"src/shared.h").read_bytes(); assert s.count(b"DEEP = 2,")==1; (T/"src/shared.h").write_bytes(s.replace(b"DEEP = 2,",b"DEEP = %d,"%layers)); shutil.copy(net,T/"src/guesser.bin")
shutil.copytree(W/"windows/asm/derived/src/gpu",D/"src/gpu"); [shutil.copy(W/"windows/asm/derived"/f,D/f) for f in ("build.cmd","recover.py")]
def functions(b):
    L=b.replace(b"\r",b"").split(b"\n"); at=[0]+[i-1 if L[i-1].strip().startswith(b"// .globl") else i for i,l in enumerate(L) if l.startswith((b".func ",b".visible .entry "))]
    assert len(at)==len(NAMES),len(at); return {n:b"\n".join(l.rstrip() for l in L[a:z]).rstrip()+b"\n" for n,a,z in zip(NAMES,at,at[1:]+[len(L)])}
env={**os.environ,"PATH":r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;"+os.environ["PATH"]}
def ptx(src,out):
    c=T/"build/ptx.cmd"; c.write_text(f'@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul 2>nul\nnvcc -ptx -O3 -std=c++20 -arch=sm_89 -Xcompiler "/O2 /EHsc /W3 /utf-8" "{src}" -o "{out}"\n'); r=subprocess.run(["cmd","/c",str(c)],env=env,capture_output=True,text=True); assert r.returncode==0,r.stdout[-2000:]
ptx(T/"src/kernels.cu",T/"build/new.ptx"); new=functions((T/"build/new.ptx").read_bytes()); old=new
if layers!=2:
    (T/"two").mkdir(); (T/"two/shared.h").write_bytes(s); shutil.copy(T/"src/kernels.cu",T/"two/kernels.cu"); ptx(T/"two/kernels.cu",T/"build/two.ptx"); old=functions((T/"build/two.ptx").read_bytes())
clean=lambda b: "\n".join(l.rstrip() for l in b.decode().replace("\r","").split("\n"))
for n in MINE:
    m,edits=carry.carry(clean(old[n]),clean((D/"src/gpu"/f"{n}.ptx").read_bytes()),clean(new[n])); print(n,edits,"edits carried")
    if layers==2: assert m.split()==clean((D/"src/gpu"/f"{n}.ptx").read_bytes()).split()
    else: (D/"src/gpu"/f"{n}.ptx").write_bytes(m.encode())
r=subprocess.run(["cmd","/c",str(D/"build.cmd")],env={**env,"ASM_PYTHON":sys.executable},capture_output=True,text=True)
if r.returncode or not (D/"build/dory.exe").exists(): sys.exit(r.stdout[-2500:]+r.stderr[-2500:])
shutil.copy(D/"build/dory.exe",T/"build/dory.exe"); print("built",name,(T/"build/dory.exe").stat().st_size)
