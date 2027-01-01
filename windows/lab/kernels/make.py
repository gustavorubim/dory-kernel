"""make.py NAME SOURCE_TREE [force]: builds a copy of an engine. force: every pass checks seven guesses, to time the widest pass."""
import sys, shutil, subprocess, pathlib
H=pathlib.Path(__file__).parent; name,tree=sys.argv[1],pathlib.Path(sys.argv[2]); d=H/name/"windows"
(d/"src").mkdir(parents=True,exist_ok=True); shutil.copy(tree/"windows/build.cmd",d/"build.cmd")
for f in ("shared.h","json.h","dory.cpp","kernels.cu","guesser.bin"): shutil.copy(tree/"windows/src"/f,d/"src"/f)
if "force" in sys.argv:
    p=d/"src/dory.cpp"; s=p.read_text(encoding="utf-8")
    def sub(a,b):
        global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
    import re
    s,n=re.subn(r"extra_cost\[\] = \{[^}]*\}","extra_cost[] = {-9.f,-10.f,-11.f,-12.f,-13.f,-14.f,-15.f}",s); assert n==1
    s,n=re.subn(r"sure\[0\] \* sure\[1\] \* sure\[2\] >= [0-9.]+f","true",s); assert n==1
    p.write_text(s,encoding="utf-8")
r=subprocess.run(["cmd","/c",str(d/"build.cmd")],capture_output=True,text=True)
if r.returncode or not (d/"build/dory.exe").exists(): sys.exit(r.stdout[-3000:]+r.stderr[-1000:])
u=subprocess.run([r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\cuobjdump.exe","-res-usage",str(d/"build/dory.exe")],capture_output=True,text=True).stdout
import re; print("built",name,re.findall(r"runILi(\d+)ELb(\d).*?\n\s+REG:(\d+) STACK:(\d+)",u))
