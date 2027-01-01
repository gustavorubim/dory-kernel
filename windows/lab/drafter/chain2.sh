#!/bin/bash
# chain2.sh : the afternoon's order. Data first, then today's shape with more text, the size ladder, and the deeper network.
cd $(cd "$(git rev-parse --git-common-dir)/.." && pwd)/build/attention/arena
ALL=old,big0,big1,real0,real1,real2,real3
until tail -1 ../../real/real3.log 2>/dev/null | grep -q "words made in"; do sleep 5; done
sleep 5; echo "data ready $(date +%H:%M)"
PY="uv run --offline --with numpy python -u"
$PY big.py more_data
$PY study.py ladder_a.json 6000 $ALL
$PY big.py deep4_gqa
$PY study.py ladder_b.json 6000 $ALL
echo "chain done $(date +%H:%M)"
