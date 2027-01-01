#!/bin/bash
# chain3.sh : data, then the judge and the engine timings while the graphics card is empty, then the long trainings.
R=$(cd "$(git rev-parse --git-common-dir)/.." && pwd); cd $R/build/attention/arena
ALL=old,big0,big1,real0,real1,real2,real3
PY="uv run --offline --with numpy python -u"
until tail -1 ../../real/real3.log 2>/dev/null | grep -q "words made in"; do sleep 5; done
sleep 5; echo "data ready $(date +%H:%M)"
until nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader,nounits | awk -F, '{exit !($1<=10 && $2<60)}'; do sleep 2; done
(cd $R && uv run --offline --project . windows/bench/run.py judge 059-paired-unpack --idea "Unpack weights two at a time as exact 16-bit pairs") > judge059.log 2>&1; echo "judge done $(date +%H:%M)"; tail -4 judge059.log
(cd ../../climb-058 && $PY bench.py 3 base pairs2 asm029 deep4 asm_deep4) > engines.log 2>&1; echo "engines timed $(date +%H:%M)"; cat engines.log
$PY big.py more_data
$PY study.py ladder_a.json 6000 $ALL
$PY big.py deep4_gqa
$PY study.py ladder_b.json 6000 $ALL
echo "chain done $(date +%H:%M)"
