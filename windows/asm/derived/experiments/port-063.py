"""asmrounds.py NAME ENGINE GUESSER.bin : the assembly engine D029 with the four prompt functions (tiles) of ENGINE, a C++ version here.
The functions are compiled from C++, and the prompt kernel's shared memory is declared for the whole file, because they use it too."""
import sys, shutil, pathlib, subprocess, os, carry
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; W=R/"worktrees/win-asm-055-best"; name,eng,net=sys.argv[1:4]
T=H/name/"windows"; D=T/"asm/derived"; NAMES=["header","tile_nvfp4_down","tile_mxfp8_down","tile_nvfp4","tile_mxfp8","resume","head_1","head_4","head_8","head_prompt","body_1","body_4","body_8","body_prompt","turn_weights","largest_block","round_rows"]
MINE=("resume","head_1","head_4","head_8","head_prompt","body_prompt")
shutil.rmtree(T,ignore_errors=True); (T/"src").mkdir(parents=True); (T/"build").mkdir(); (D/"src").mkdir(parents=True)
show=lambda p: subprocess.run(["git","-C",str(R),"show",p],capture_output=True,check=True).stdout
for f in ("kernels.cu","dory.cpp","json.h","shared.h"): (T/"src"/f).write_bytes(show(f"1022f21:windows/src/{f}"))
shutil.copy(net,T/"src/guesser.bin")
if len(sys.argv)>4: subprocess.run([sys.executable,str(H/"columns.py"),str(T/"src"),*sys.argv[4:6],"host"],check=True)     # two lists of steps
shutil.copytree(W/"windows/asm/derived/src/gpu",D/"src/gpu"); [shutil.copy(W/"windows/asm/derived"/f,D/f) for f in ("build.cmd","recover.py")]
def functions(b):
    L=b.replace(b"\r",b"").split(b"\n"); at=[0]+[i-1 if L[i-1].strip().startswith(b"// .globl") else i for i,l in enumerate(L) if l.startswith((b".func ",b".visible .entry "))]
    assert len(at)==len(NAMES),len(at); return {n:b"\n".join(l.rstrip() for l in L[a:z]).rstrip()+b"\n" for n,a,z in zip(NAMES,at,at[1:]+[len(L)])}
env={**os.environ,"PATH":r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;"+os.environ["PATH"]}
def ptx(src,out):
    c=T/"build/ptx.cmd"; c.write_text(f'@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul 2>nul\nnvcc -ptx -O3 -std=c++20 -arch=sm_89 -Xcompiler "/O2 /EHsc /W3 /utf-8" "{src}" -o "{out}"\n'); r=subprocess.run(["cmd","/c",str(c)],env=env,capture_output=True,text=True); assert r.returncode==0,r.stdout[-2000:]

shutil.copy(H/eng/"windows/src/kernels.cu",T/"build/kernels.cu"); shutil.copy(T/"src/shared.h",T/"build/shared.h"); ptx(T/"build/kernels.cu",T/"build/new.ptx"); new=functions((T/"build/new.ptx").read_bytes())
G=D/"src/gpu"; body=(G/"body_prompt.ptx").read_bytes().decode(); crlf="\r\n" in body; body=body.replace("\r\n","\n"); import re
for n in ("tile_nvfp4_down","tile_mxfp8_down","tile_nvfp4","tile_mxfp8"):
    f=new[n].decode(); name=re.search(r"\.func (_Z5tiles\w+)\(",f)[1]; old=re.search(r"\.func (_Z5tiles\w+)\(",(G/f"{n}.ptx").read_bytes().decode())[1]; assert name.startswith(old) and name!=old,(name,old)
    (G/f"{n}.ptx").write_bytes(f.encode()); call=f"\tcall.uni\n\t{old}, \n\t(\n\tparam0,\n\tparam1\n\t);\n"; call=call if call in body else call.replace(", \n",",\n"); assert body.count(call)==1,(n,body.count(call))
    assert "param_2" not in f; body=body.replace(call,call.replace(old,name))
v=re.findall(r"\t\.shared [^\n]*E6shared\[8320\];\n",body); assert len(v)==1; body=body.replace(v[0],""); at=G/"header.ptx"; h=at.read_bytes().decode().replace("\r\n","\n"); at.write_bytes((h.rstrip()+"\n\n"+v[0].strip()+"\n\n").encode())
(G/"body_prompt.ptx").write_bytes((body.replace("\n","\r\n") if crlf else body).encode())
r=subprocess.run(["cmd","/c",str(D/"build.cmd")],env={**env,"ASM_PYTHON":sys.executable},capture_output=True,text=True)
if r.returncode or not (D/"build/dory.exe").exists(): sys.exit(r.stdout[-2500:]+r.stderr[-2500:])
shutil.copy(D/"build/dory.exe",T/"build/dory.exe"); print("built",name,(T/"build/dory.exe").stat().st_size)
