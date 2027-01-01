"""loop.py ENGINE [NT]: machine instructions in each loop that uses the tensor cores, or in the largest ones."""
import re,collections,subprocess,sys,pathlib
H=pathlib.Path(__file__).parent; nt=sys.argv[2] if len(sys.argv)>2 else "8"
t=subprocess.run([r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\cuobjdump.exe","-sass","-fun",f"_Z3runILi{nt}ELb0EEvPK2Opii4PassPjj",str(H/sys.argv[1]/"windows/build/dory.exe")],capture_output=True,text=True).stdout
ins=[(int(m[1],16),m[2]) for m in re.finditer(r"/\*([0-9a-f]{4,})\*/\s+(.*?);",t)]; at={a:i for i,(a,_) in enumerate(ins)}
for i,(a,x) in enumerate(ins):
    m=re.search(r"BRA\S*\s+.*?0x([0-9a-f]+)",x)
    if m and int(m[1],16)<a and int(m[1],16) in at:
        body=ins[at[int(m[1],16)]:i+1]; n=sum("HMMA" in y for _,y in body)
        if n and len(body)<3000: print(len(body),"instructions",collections.Counter(re.sub(r"^@!?U?P\d+\s+","",y).split()[0].split(".")[0] for _,y in body).most_common(26))
