#!/bin/bash
# Milestone M0, step 1. Builds the llama.cpp fork from NVIDIA's model card and
# downloads their official NVFP4 GGUF (4.64 GB). Both are pinned.
set -euo pipefail
cd "$(dirname "$0")/.."

COMMIT=98738892f86939ae07284cf42bee617f5e3fa748
GGUF_REV=dcf982a8d9ff3153f8c3e4c1e6978a66cdda3e2e
GGUF=NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4.gguf
SRC=third_party/llama.cpp-dory

command -v cmake >/dev/null || { echo "cmake is missing: brew install cmake"; exit 1; }
OPENSSL="$(brew --prefix openssl@3)"
[ -d "$OPENSSL" ] || { echo "openssl@3 is missing: brew install openssl@3"; exit 1; }

if [ ! -d "$SRC" ]; then
  mkdir -p third_party
  git clone --filter=blob:none --branch nemotron-academia https://github.com/shan18/llama.cpp.git "$SRC"
fi
git -C "$SRC" checkout --detach "$COMMIT"

# Flags as documented in the model card for Apple Silicon.
HF_UI_VERSION=b12110 cmake -S "$SRC" -B "$SRC/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=ON \
  -DLLAMA_OPENSSL=ON -DOPENSSL_ROOT_DIR="$OPENSSL"
cmake --build "$SRC/build" --target llama-server --parallel

hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF "$GGUF" --revision "$GGUF_REV" --local-dir models/baseline
shasum -a 256 "models/baseline/$GGUF" | grep -q '^e7b9c78217f8' || { echo "Checksum mismatch on $GGUF"; exit 1; }

"$SRC/build/bin/llama-server" --list-devices
echo "Baseline ready. Next: uv run bench/run.py baseline"
