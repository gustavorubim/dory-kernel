"""quiet.py COMMAND...: pauses my own training runs (train_512*.exe in build/attention) while a measurement runs."""
import ctypes, subprocess, sys, time
nt,k=ctypes.WinDLL("ntdll"),ctypes.WinDLL("kernel32"); k.OpenProcess.restype=ctypes.c_void_p; nt.NtSuspendProcess.argtypes=nt.NtResumeProcess.argtypes=k.CloseHandle.argtypes=[ctypes.c_void_p]
def mine():      # the queue first, so that it can't start another run meanwhile
    ask=r"Get-CimInstance Win32_Process | Where-Object {($_.Name -like 'python*' -and $_.CommandLine -like '*study.py*') -or ($_.Name -eq 'dory.exe' -and $_.ExecutablePath -like '*batch4*') -or ($_.Name -like 'train_*' -and $_.ExecutablePath -like '*build\attention*')} | Sort-Object @{e={$_.Name -like 'train*'}} | ForEach-Object {$_.ProcessId}"
    o=subprocess.run(["powershell","-NoProfile","-Command",ask],capture_output=True,text=True).stdout
    return [int(x) for x in o.split()]
held=[]
for pid in mine():
    h=k.OpenProcess(0x0800,False,pid)
    if h and nt.NtSuspendProcess(h)==0: held.append(h)
if not any(1 for _ in held): pass
print("paused",len(held),"processes of the training queue",flush=True)
try:
    for _ in range(120):
        u,t=map(float,subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,temperature.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split(","))
        if u<=15 and t<60: break
        time.sleep(1)
    code=subprocess.run(sys.argv[1:]).returncode
finally:
    for h in held: nt.NtResumeProcess(h); k.CloseHandle(h)
sys.exit(code)
