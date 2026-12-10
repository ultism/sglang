#!/usr/bin/env bash
# Build the torch-native (TORCH_LIBRARY) Ergo MUSA op library.
set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-$(cd "$SRC/../.." && pwd)/ergo_musa_ops.so}
export TORCH_MUSA_ARCH_LIST=${TORCH_MUSA_ARCH_LIST:-31}
export MATE_DATA=${MATE_DATA:-/usr/local/lib/python3.12/dist-packages/mate/data}

cd "$SRC"
python3 setup.py build_ext --inplace
cp -f sglang_ergo_musa_ops.cpython-*.so "$OUT"
echo "built $OUT"