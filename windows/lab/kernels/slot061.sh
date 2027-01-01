#!/bin/bash
R=$(cd "$(git rev-parse --git-common-dir)/.." && pwd); cd $R
while tasklist | grep -qi "train_"; do sleep 1; done; sleep 3
uv run --offline --project . windows/bench/run.py judge 061-last-round --idea "Share the last round's jobs between warps when reading a prompt, on 060's drafter and kernels" > build/attention/arena/judge061.log 2>&1; grep "round" build/attention/arena/judge061.log | head -5; tail -n 1 build/attention/arena/judge061.log
cd build/climb-058; uv run --offline --with numpy python bench.py 2 base more port6 asm_more | tee engines061.log
rm -f $R/build/attention/arena/hold; echo "slot over $(date +%H:%M)"
