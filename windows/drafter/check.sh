#!/bin/bash
# check.sh "OPTIONS" ... : compares each gradient with the measured change of the loss, for each design
B="$(git rev-parse --show-toplevel)/build"; k=0
for o in "$@"; do bin/train_512_3_4.exe --data $B/batch/data,$B/batch4/big0 --init all512.init --attention 1 --out runs/check$k --check 1 $o 2>&1 | python -c "
import sys,re
bad=[];n=0
for l in sys.stdin:
    m=re.match(r'(\w+): expected change ([-\d.]+), measured ([-\d.]+)',l)
    if m:
        a,b=float(m[2]),float(m[3]); n+=1
        if abs(a-b)>max(.08*abs(a),.0006): bad.append(l.strip())
print('$o:',n,'matrices checked,',len(bad),'differ',*bad[:6],sep=' ')"; k=$((k+1)); done
