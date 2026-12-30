#!/bin/bash
# start.sh STAGE : what comes before the climb. Stages: exam, check, base
cd "$(dirname "$0")"; B="$(git rev-parse --show-toplevel)/build"; T=bin/train_512_3_4.exe
D=$B; COMMON="--data $D/batch/data,$D/batch4/big0,$D/batch4/big1 --init all512.init --attention 1"
case $1 in
exam) cd $B; ./batch4/windows/build/dory.exe --model "$(cygpath -w ../models/Dory2.0-4B-NVFP4)" --loops 2 --ctx 1024 --prompts real/exam.bin --out real/exam --longest 600 --seconds 600 --scale batch/data.scale --depths 7 > real/exam.log 2>&1; tail -2 real/exam.log; ls -l real/exam.*;;
check) i=0; for o in "--layers 1" "--layers 2 --aux 1" "--untied 1" "--linear 1" "--block 3 --layers 2" "--block 4 --layers 2"; do echo "== $o"; $T $COMMON --out runs/check$i --check 1 $o 2>&1 | tail -n +3; i=$((i+1)); done;;
base) python - <<'P'
import json, subprocess; R=subprocess.run(["git","rev-parse","--show-toplevel"],capture_output=True,text=True).stdout.strip()+"/build/train/"
json.dump([{"name":"engine","about":"the drafter in the engine now","sets":"old,big0,big1","options":{"from":R+"att512","steps":0}},
{"name":"prior","about":"the old trainer: Adam with steps of one size, old texts only","sets":"old,-big0,-big1","program":"before_speed","options":{"cosine":0}}],open("round_base.json","w"),indent=1)
P
python pipeline.py race round_base.json && uv run --with numpy python -c "
import climb as C
for n in ('engine','prior'): print(n,C.plain(C.result(n,{})))" && uv run --with numpy python climb.py noise;;
esac
