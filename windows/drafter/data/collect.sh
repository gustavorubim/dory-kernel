#!/bin/bash
# collect.sh K... : the model answers part K of the real people's questions
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/build"
for k in "$@"; do
  ./batch4/windows/build/dory.exe --model "$(cygpath -w ../models/Dory2.0-4B-NVFP4)" --loops 2 --ctx 1024 --prompts real/real$k.bin --out real/real$k --longest 600 --seconds 2400 --scale batch/data.scale --depths 7 > real/real$k.log 2>&1
  echo "part $k: $(tail -1 real/real$k.log)"
done
