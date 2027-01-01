#!/bin/bash
# chain5.sh : when the new answers are ready, train more_text once more on all of it, then the last size of the ladder.
R=$(cd "$(git rev-parse --git-common-dir)/.." && pwd); cd $R/build/attention/arena
PY="uv run --offline --with numpy python -u"
until tail -n 1 ../../real/real4.log 2>/dev/null | grep -q "words made in"; do sleep 3; done
sleep 3; echo "data ready $(date +%H:%M)"
$PY big.py again
$PY study.py ladder.json 4000 old,big0,big1,real0,real1,real2,real3
echo "chain done $(date +%H:%M)"
