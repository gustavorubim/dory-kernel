"""patchv.py BASE NAME PATCH [args]: copies an engine, applies a patch script, builds."""
import sys, shutil, pathlib, subprocess, re
H=pathlib.Path(__file__).parent; a,b,patch,*rest=sys.argv[1:]
shutil.copytree(H/a/"windows/src",H/b/"windows/src",dirs_exist_ok=True); shutil.copy(H/a/"windows/build.cmd",H/b/"windows/build.cmd")
subprocess.run([sys.executable,"-I",patch,str(H/b/"windows/src/kernels.cu"),*rest],check=True)
r=subprocess.run(["cmd","/c",str(H/b/"windows/build.cmd")],capture_output=True,text=True)
if r.returncode: sys.exit(b+r.stdout[-3500:])
u=subprocess.run([r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\cuobjdump.exe","-res-usage",str(H/b/"windows/build/dory.exe")],capture_output=True,text=True).stdout
print("built",b,re.findall(r"runILi([48])ELb0.*?\n\s+REG:(\d+) STACK:(\d+)",u))
