import subprocess, sys
for a in (["close.py","port6","col64","asm_lines","asm_col64"],["lengths_short.py","l1","col64","asm_lines","asm_col64"],["quick.py","1","l1","col64","asm_lines","asm_col64"]): subprocess.run([sys.executable,*a],check=True); print(flush=True)
