#pragma once

// Graph-safe compaction between DeepEP low-latency packed expert slots and a
// dense route-major workspace.  The low-latency layout is
// [local_experts, max_rows, hidden]; valid rows for expert e occupy
// [e, 0:counts[e], :].  The compact layout stores those rows in expert order
// at offsets[e]:offsets[e]+counts[e], where offsets is the exclusive prefix
// sum of counts.  No host synchronization or data-dependent allocation is
// needed, so both kernels are safe during MUSA graph capture.

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

namespace ergo_musa {

__global__ void gather_packed_compact_kernel(
    const __mt_bfloat16* packed,
    const int* counts,
    const int* src_offsets,
    const int* dst_offsets,
    __mt_bfloat16* compact,
    int32_t* compact_ids,
    int max_rows,
    int hidden) {
  const int row = static_cast<int>(blockIdx.x);
  const int expert = row / max_rows;
  const int slot = row - expert * max_rows;
  if (slot >= counts[expert]) return;
  const int dst = dst_offsets[expert] + slot;
  if (threadIdx.x == 0) compact_ids[dst] = expert;
  const int64_t src_base = static_cast<int64_t>(row) * hidden;
  const int64_t dst_base = static_cast<int64_t>(dst) * hidden;
  for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
    compact[dst_base + col] = packed[src_base + col];
  }
}

__global__ void scatter_packed_compact_kernel(
    const __mt_bfloat16* compact,
    const int* counts,
    const int* src_offsets,
    const int* dst_offsets,
    __mt_bfloat16* packed,
    int max_rows,
    int hidden) {
  const int row = static_cast<int>(blockIdx.x);
  const int expert = row / max_rows;
  const int slot = row - expert * max_rows;
  if (slot >= counts[expert]) return;
  const int src = src_offsets[expert] + slot;
  const int64_t src_base = static_cast<int64_t>(src) * hidden;
  const int64_t dst_base = static_cast<int64_t>(row) * hidden;
  for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
    packed[dst_base + col] = compact[src_base + col];
  }
}

inline void gather_packed_compact(
    const __mt_bfloat16* packed,
    const int* counts,
    const int* src_offsets,
    const int* dst_offsets,
    __mt_bfloat16* compact,
    int32_t* compact_ids,
    int experts,
    int max_rows,
    int hidden,
    musaStream_t stream = 0) {
  const int rows = experts * max_rows;
  if (rows == 0) return;
  gather_packed_compact_kernel<<<rows, 256, 0, stream>>>(
      packed, counts, src_offsets, dst_offsets, compact, compact_ids,
      max_rows, hidden);
}

inline void scatter_packed_compact(
    const __mt_bfloat16* compact,
    const int* counts,
    const int* src_offsets,
    const int* dst_offsets,
    __mt_bfloat16* packed,
    int experts,
    int max_rows,
    int hidden,
    musaStream_t stream = 0) {
  const int rows = experts * max_rows;
  if (rows == 0) return;
  scatter_packed_compact_kernel<<<rows, 256, 0, stream>>>(
      compact, counts, src_offsets, dst_offsets, packed, max_rows, hidden);
}

}  // namespace ergo_musa
