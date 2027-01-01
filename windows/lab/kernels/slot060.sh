#!/bin/bash
R=$(cd "$(git rev-parse --git-common-dir)/.." && pwd); cd $R; sleep 6
uv run --offline --project . windows/bench/run.py judge 060-more-text --idea "A drafter that has read 36% more text, from averaged weights, on 059's kernels" > build/attention/arena/judge060.log 2>&1; tail -1 build/attention/arena/judge060.log; grep "round" build/attention/arena/judge060.log | head -5
cd build/climb-058; uv run --offline --with numpy python asmduel.py asm029 asm_more duel_asm060.json 2>&1 | tail -32
uv run --offline --with numpy python bench.py 3 base more asm029 asm_more | tee engines060.log
rm -f $R/build/attention/arena/hold; echo "slot over $(date +%H:%M)"
