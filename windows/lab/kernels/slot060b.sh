#!/bin/bash
R=$(cd "$(git rev-parse --git-common-dir)/.." && pwd); cd $R
while tasklist | grep -qi "train_"; do sleep 1; done; sleep 4
uv run --offline --project . windows/bench/run.py judge 060-more-text --idea "A drafter that has read 36% more text, from averaged weights, on 059's kernels" > build/attention/arena/judge060b.log 2>&1; tail -1 build/attention/arena/judge060b.log
rm -f build/attention/arena/hold; echo "slot over $(date +%H:%M)"
