#pragma once

// Ergo per-route expert output RMSNorm + weighted route sum.
//
// Matches the mathematical contract of SGLang's
// expert_rmsnorm_weighted_sum / _expert_rms_norm_inplace_kernel +
// _weighted_route_sum_kernel:
//   x       = round_bf16(expert_out[token, slot, :])
//   rstd    = rsqrt(mean(x^2) + eps)          # over the full hidden dim
//   normed  = round_bf16(x * rstd * norm_scale[expert_id])
//   out[t]  = bf16( sum_slot normed * route_weight[t, slot] )
// route_weights are expected to already include the router's
// routed_scaling_factor (TopK apply_routed_scaling_factor_on_output=True).
//
// expert_id < 0 or >= num_experts marks a route owned by another rank and is
// forced to zero, matching the upstream is_local mask (and avoiding NaN
// contamination from stale route buffers).
//
// Two kernels are used deliberately. A single fused kernel serializes the
// per-route reductions and is slower at serving batch sizes; this module uses
// one CTA per route for RMSNorm (routes are independent) and one CTA per token
// for the weighted sum. The public entry point launches both.

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

namespace ergo_musa {

constexpr int kRouteThreads = 256;
constexpr int kHidden = 8192;
constexpr int kRouteColsPerThread = kHidden / kRouteThreads;  // 32

__device__ __forceinline__ float route_round_bf16(float value) {
  return static_cast<float>(__mt_bfloat16(value));
}

// normalized_out: [tokens, topk, hidden] FP32 values that are BF16-rounded.
__global__ void route_rmsnorm_normalize_kernel(
    const float* expert_out,
    const int32_t* expert_ids,
    const float* norm_scales,
    float* normalized_out,
    int routes,
    int hidden,
    int num_experts,
    float eps,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  __shared__ float reduce[kRouteThreads];
  const int route = blockIdx.x;
  const int tid = threadIdx.x;
  if (route >= routes) return;

  const int expert = expert_ids[route];
  if (expert < 0 || expert >= num_experts) {
    for (int col = tid; col < hidden; col += kRouteThreads) {
      normalized_out[route * hidden + col] = 0.0f;
    }
    return;
  }
  if (counts != nullptr) {
    const int slot = route - expert * max_rows_per_expert;
    if (slot >= counts[expert]) return;
  }

  float values[kRouteColsPerThread];
  float partial = 0.0f;
#pragma unroll
  for (int i = 0; i < kRouteColsPerThread; ++i) {
    const int col = tid + i * kRouteThreads;
    values[i] = route_round_bf16(expert_out[route * hidden + col]);
    partial += values[i] * values[i];
  }
  reduce[tid] = partial;
  __syncthreads();
  for (int offset = kRouteThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) reduce[tid] += reduce[tid + offset];
    __syncthreads();
  }
  const float rstd = rsqrtf(reduce[0] / static_cast<float>(hidden) + eps);
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kRouteColsPerThread; ++i) {
    const int col = tid + i * kRouteThreads;
    const float scale = norm_scales[expert * hidden + col];
    normalized_out[route * hidden + col] =
        route_round_bf16(values[i] * rstd * scale);
  }
}

// BF16-output variant used by the packed decode path. The FP32 kernel above
// writes values that are already BF16-rounded, so writing BF16 directly is
// bit-identical to the old FP32 buffer followed by a cast.
__global__ void route_rmsnorm_normalize_bf16_kernel(
    const float* expert_out,
    const int32_t* expert_ids,
    const float* norm_scales,
    __mt_bfloat16* normalized_out,
    int routes,
    int hidden,
    int num_experts,
    float eps,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  __shared__ float reduce[kRouteThreads];
  const int route = blockIdx.x;
  const int tid = threadIdx.x;
  if (route >= routes) return;

  const int expert = expert_ids[route];
  if (expert < 0 || expert >= num_experts) {
    for (int col = tid; col < hidden; col += kRouteThreads) {
      normalized_out[route * hidden + col] = __mt_bfloat16(0.0f);
    }
    return;
  }
  if (counts != nullptr) {
    const int slot = route - expert * max_rows_per_expert;
    if (slot >= counts[expert]) return;
  }

  float values[kRouteColsPerThread];
  float partial = 0.0f;
#pragma unroll
  for (int i = 0; i < kRouteColsPerThread; ++i) {
    const int col = tid + i * kRouteThreads;
    values[i] = route_round_bf16(expert_out[route * hidden + col]);
    partial += values[i] * values[i];
  }
  reduce[tid] = partial;
  __syncthreads();
  for (int offset = kRouteThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) reduce[tid] += reduce[tid + offset];
    __syncthreads();
  }
  const float rstd = rsqrtf(reduce[0] / static_cast<float>(hidden) + eps);
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kRouteColsPerThread; ++i) {
    const int col = tid + i * kRouteThreads;
    const float scale = norm_scales[expert * hidden + col];
    normalized_out[route * hidden + col] =
        __mt_bfloat16(route_round_bf16(values[i] * rstd * scale));
  }
}


// Fused K-split reduction + packed-row RMSNorm.  The split loop and the
// per-row reduction order match w4a8_ksplit_reduce_kernel followed by
// route_rmsnorm_normalize_bf16_kernel, so the BF16 output is bit-identical.
__global__ void route_rmsnorm_normalize_ksplit_bf16_kernel(
    const float* __restrict__ partial,
    const int32_t* expert_ids,
    const float* norm_scales,
    __mt_bfloat16* normalized_out,
    int routes,
    int hidden,
    int num_experts,
    float eps,
    int k_split,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  __shared__ float reduce[kRouteThreads];
  const int route = blockIdx.x;
  const int tid = threadIdx.x;
  if (route >= routes) return;

  const int expert = expert_ids[route];
  if (expert < 0 || expert >= num_experts) {
    for (int col = tid; col < hidden; col += kRouteThreads) {
      normalized_out[route * hidden + col] = __mt_bfloat16(0.0f);
    }
    return;
  }
  if (counts != nullptr) {
    const int slot = route - expert * max_rows_per_expert;
    if (slot >= counts[expert]) return;
  }

  float values[kRouteColsPerThread];
  float partial_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kRouteColsPerThread; ++i) {
    const int col = tid + i * kRouteThreads;
    float sum = 0.0f;
#pragma unroll
    for (int split = 0; split < k_split; ++split) {
      sum += partial[(split * routes + route) * hidden + col];
    }
    values[i] = route_round_bf16(sum);
    partial_sum += values[i] * values[i];
  }
  reduce[tid] = partial_sum;
  __syncthreads();
  for (int offset = kRouteThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) reduce[tid] += reduce[tid + offset];
    __syncthreads();
  }
  const float rstd = rsqrtf(reduce[0] / static_cast<float>(hidden) + eps);
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kRouteColsPerThread; ++i) {
    const int col = tid + i * kRouteThreads;
    const float scale = norm_scales[expert * hidden + col];
    normalized_out[route * hidden + col] =
        __mt_bfloat16(route_round_bf16(values[i] * rstd * scale));
  }
}

inline void route_rmsnorm_normalize_ksplit_bf16(
    const float* partial,
    const int32_t* expert_ids,
    const float* norm_scales,
    __mt_bfloat16* normalized_out,
    int routes,
    int hidden,
    int num_experts,
    float eps,
    int k_split,
    const int* counts = nullptr,
    int max_rows_per_expert = 0,
    musaStream_t stream = 0) {
  route_rmsnorm_normalize_ksplit_bf16_kernel<<<routes, kRouteThreads, 0, stream>>>(
      partial, expert_ids, norm_scales, normalized_out, routes, hidden,
      num_experts, eps, k_split, counts, max_rows_per_expert);
}

// One CTA per token. Invalid routes are forced to zero before this stage, so
// they contribute nothing even when the caller's route_weights are nonzero.
// THREADS is tunable: more threads hide the top_k serial reads better, but
// cost more CTAs at large token counts.
template <int THREADS>
__global__ void route_weighted_sum_t_kernel(
    const float* normalized,
    const float* route_weights,
    float* output,
    int tokens,
    int topk,
    int hidden) {
  constexpr int kCols = kHidden / THREADS;
  const int token = blockIdx.x;
  const int tid = threadIdx.x;
  if (token >= tokens) return;

  float accum[kCols] = {};
#pragma unroll
  for (int i = 0; i < kCols; ++i) {
    const int col = tid + i * THREADS;
    float sum = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
      const int route = token * topk + slot;
      sum += normalized[route * hidden + col] * route_weights[route];
    }
    accum[i] = sum;
  }
#pragma unroll
  for (int i = 0; i < kCols; ++i) {
    const int col = tid + i * THREADS;
    output[token * hidden + col] = route_round_bf16(accum[i]);
  }
}

constexpr int kRouteSumThreads = 1024;

inline void route_rmsnorm_normalize(
    const float* expert_out,
    const int32_t* expert_ids,
    const float* norm_scales,
    float* normalized_out,
    int routes,
    int hidden,
    int num_experts,
    float eps,
    musaStream_t stream = 0,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  route_rmsnorm_normalize_kernel<<<routes, kRouteThreads, 0, stream>>>(
      expert_out, expert_ids, norm_scales, normalized_out,
      routes, hidden, num_experts, eps, counts, max_rows_per_expert);
}

inline void route_rmsnorm_normalize_bf16(
    const float* expert_out,
    const int32_t* expert_ids,
    const float* norm_scales,
    __mt_bfloat16* normalized_out,
    int routes,
    int hidden,
    int num_experts,
    float eps,
    musaStream_t stream = 0,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  route_rmsnorm_normalize_bf16_kernel<<<routes, kRouteThreads, 0, stream>>>(
      expert_out, expert_ids, norm_scales, normalized_out,
      routes, hidden, num_experts, eps, counts, max_rows_per_expert);
}

// Convenience launch for the two-kernel finalizer. `normalized_scratch` must
// hold at least tokens*topk*hidden floats.
inline void route_rmsnorm_weighted_sum(
    const float* expert_out,
    const int32_t* expert_ids,
    const float* route_weights,
    const float* norm_scales,
    float* normalized_scratch,
    float* output,
    int tokens,
    int topk,
    int hidden,
    int num_experts,
    float eps,
    musaStream_t stream = 0) {
  route_rmsnorm_normalize_kernel<<<tokens * topk, kRouteThreads, 0, stream>>>(
      expert_out, expert_ids, norm_scales, normalized_scratch,
      tokens * topk, hidden, num_experts, eps);
  route_weighted_sum_t_kernel<kRouteSumThreads>
      <<<tokens, kRouteSumThreads, 0, stream>>>(
          normalized_scratch, route_weights, output, tokens, topk, hidden);
}

}  // namespace ergo_musa