#!/bin/bash
R=$(cd "$(git rev-parse --git-common-dir)/.." && pwd); cd $R; sleep 2
uv run --offline --project . windows/bench/run.py judge 061-last-round --idea "Share the last round's jobs between warps when reading a prompt, on 060's drafter and kernels" > build/attention/arena/judge061b.log 2>&1; grep "round" build/attention/arena/judge061b.log | head -5; tail -n 1 build/attention/arena/judge061b.log; date +%H:%M
