"""hold.py suspend|resume PID... : pauses or continues my own processes."""
import ctypes, sys
nt,k=ctypes.WinDLL("ntdll"),ctypes.WinDLL("kernel32"); k.OpenProcess.restype=ctypes.c_void_p; nt.NtSuspendProcess.argtypes=nt.NtResumeProcess.argtypes=[ctypes.c_void_p]
for p in sys.argv[2:]:
    h=k.OpenProcess(0x0800,False,int(p)); print(p,(nt.NtSuspendProcess if sys.argv[1]=="suspend" else nt.NtResumeProcess)(h) if h else "not found")
