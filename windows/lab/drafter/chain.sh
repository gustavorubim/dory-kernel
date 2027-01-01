#!/bin/bash
# chain.sh : the afternoon's order. Data first, then today's shape with more text, then the size ladder and the deeper network.
cd $(cd "$(git rev-parse --git-common-dir)/.." && pwd)/build/attention/arena
ALL=old,big0,big1,real0,real1,real2,real3
until grep -q '"what": "final"' runs/gqa2_3layers.jsonl; do sleep 2; done
sleep 3; python ../../climb-058/hold.py resume 32516; echo "data again $(date +%H:%M)"
until tail -1 ../../real/real3.log 2>/dev/null | grep -q "words made in"; do sleep 5; done
sleep 5; echo "data ready $(date +%H:%M)"
PY="uv run --offline --with numpy python -u"
$PY big.py more_data
$PY - <<'P'
import json
L=json.load(open("ladder.json")); json.dump([e for e in L if e["name"] in("size_1x","size_2x")],open("ladder_a.json","w")); json.dump([e for e in L if e["name"]=="size_5x"],open("ladder_b.json","w"))
P
$PY study.py ladder_a.json 8000 $ALL
$PY big.py deep4_gqa
$PY study.py ladder_b.json 8000 $ALL
echo "chain done $(date +%H:%M)"
