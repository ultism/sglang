#!/usr/bin/env bash
# Build the torch-native LPLB MUSA op library (TORCH_LIBRARY, no pybind).
set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT_DIR=${OUT_DIR:-$(cd "$SRC/../.." && pwd)}
export TORCH_MUSA_ARCH_LIST=${TORCH_MUSA_ARCH_LIST:-31}
export MATE_DATA=${MATE_DATA:-/usr/local/lib/python3.12/dist-packages/mate/data}

cd "$SRC"
python3 setup.py build_ext --inplace
cp -f sglang_lplb_musa_ops.cpython-*.so "$OUT_DIR/"
echo "built $OUT_DIR/sglang_lplb_musa_ops.cpython-*.so"