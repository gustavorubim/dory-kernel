"""carry.carry(base, ours, theirs): base -> ours is a hand edit of the assembly line, base -> theirs a new compilation in which all registers have
other numbers. Finds the edited lines in theirs, renames the registers of the edit, and applies it. Fails if a line has no certain counterpart."""
import difflib, re
REG=re.compile(r"%(?:rd|rs|r|f|p)\d+"); LAB=re.compile(r"\$L__\w+")
plain=lambda l: re.sub(r"<\d+>","<#>",LAB.sub("L",REG.sub(lambda m: re.sub(r"\d+","#",m[0]),l)))
def carry(base,ours,theirs):
    b,o,t=base.split("\n"),ours.split("\n"),theirs.split("\n"); where={}
    for tag,i1,i2,j1,j2 in difflib.SequenceMatcher(None,list(map(plain,b)),list(map(plain,t)),autojunk=False).get_opcodes():
        if tag=="equal": where.update(zip(range(i1,i2),range(j1,j2)))
    edits=[]
    for tag,i1,i2,j1,j2 in difflib.SequenceMatcher(None,b,o,autojunk=False).get_opcodes():
        if tag=="equal": continue
        names={}
        if i1==i2: k=where[i1-1]+1; assert where[i1]==k,("insert",i1); near=[i1-1,i1]
        else: k=where[i1]; assert all(where[i1+n]==k+n for n in range(i2-i1)),("replace",i1); near=range(i1,i2)
        for i in near:
            for x,y in zip(REG.findall(b[i]),REG.findall(t[where[i]])): assert names.setdefault(x,y)==y
        new=[]
        for l in o[j1:j2]:
            for r in REG.findall(l): assert r in names,("register",r,l)
            new.append(REG.sub(lambda m:names[m[0]],l))
        edits.append((k,k+i2-i1,new))
    for a,z,new in sorted(edits,reverse=True): t[a:z]=new
    return "\n".join(t),len(edits)
