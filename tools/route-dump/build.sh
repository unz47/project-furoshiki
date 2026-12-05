#!/usr/bin/env bash
# Build furoshiki-route-dump against a llama.cpp checkout.
#   tools/route-dump/build.sh /path/to/llama.cpp [extra cmake args, e.g. -DGGML_CUDA=ON]
set -euo pipefail
LLAMA="${1:?usage: build.sh /path/to/llama.cpp [cmake args]}"; shift || true
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$LLAMA/examples/furoshiki-route-dump"
mkdir -p "$DEST"
cp "$HERE/route-dump.cpp" "$HERE/CMakeLists.txt" "$DEST/"
grep -q "furoshiki-route-dump" "$LLAMA/examples/CMakeLists.txt" || echo "add_subdirectory(furoshiki-route-dump)" >> "$LLAMA/examples/CMakeLists.txt"
cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_EXAMPLES=ON "$@"
cmake --build "$LLAMA/build" --target furoshiki-route-dump llama-quantize llama-imatrix llama-perplexity -j "$(nproc 2>/dev/null || echo 4)"
echo "built: $LLAMA/build/bin/furoshiki-route-dump"
