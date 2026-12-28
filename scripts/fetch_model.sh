#!/bin/bash
# Re-creates models/Dory2.0-4B-NVFP4 (3.52 GB) at the pinned revision. Already done on this Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=models/Dory2.0-4B-NVFP4
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 --revision c742a9b455dc13e157115dbffad89115a73572c4 --local-dir "$DIR"
cd "$DIR" && shasum -a 256 -c <<'SUMS'
39875ec0cc6e97bec5ed1a2834010f3366e7f97a02b4a072be1de9a9e7450376  model-00001-of-00002.safetensors
5a949eb7344ac73695a9db08d4d4e03df40419d15aed66b643b9ad689ae2d1e6  model-00002-of-00002.safetensors
623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7  tokenizer.json
SUMS
