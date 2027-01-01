"""variant.py BASE NAME 'old=>new' ...: copies an engine folder, edits its kernels, builds it."""
import sys, shutil, pathlib, subprocess, re
H=pathlib.Path(__file__).parent; a,b,*edits=sys.argv[1:]
shutil.copytree(H/a/"windows/src",H/b/"windows/src",dirs_exist_ok=True); shutil.copy(H/a/"windows/build.cmd",H/b/"windows/build.cmd")
p=H/b/"windows/src/kernels.cu"; s=p.read_bytes().decode().replace("\r\n","\n")
for e in edits:
    x,y=e.split("=>"); assert s.count(x)>=1,x; s=s.replace(x,y)
p.write_bytes(s.encode())
r=subprocess.run(["cmd","/c",str(H/b/"windows/build.cmd")],capture_output=True,text=True)
if r.returncode: sys.exit(b+r.stdout[-2500:])
u=subprocess.run([r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\cuobjdump.exe","-res-usage",str(H/b/"windows/build/dory.exe")],capture_output=True,text=True).stdout
print("built",b,re.findall(r"runILi8ELb0.*?\n\s+REG:(\d+) STACK:(\d+)",u))
