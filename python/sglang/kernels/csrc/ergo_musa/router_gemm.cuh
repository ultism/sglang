#pragma once

#include <musa_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace k32::router {

// Small-M FP32 router GEMM for decode.  The checkpoint stores router weights
// in BF16; converting them to FP32 for a 128x128 SGEMM wastes both memory
// bandwidth and almost the whole M tile when the decode batch is 1..16.
//
// One CTA owns one expert row.  Weights are streamed coalesced into shared
// memory, then one thread per token accumulates the dot product in K order.
// This is bit-identical to the reference FP32 GEMM while avoiding the SGEMM
// tile waste and the BF16->FP32 weight conversion.
constexpr int kRouterMaxTokens = 256;
constexpr int kRouterThreads = 256;

__global__ void __launch_bounds__(kRouterThreads) router_gemm_kernel(
    const __mt_bfloat16* __restrict__ hidden,
    const __mt_bfloat16* __restrict__ weight,
    float* __restrict__ output,
    int tokens, int experts, int hidden_size) {
  extern __shared__ __mt_bfloat16 expert_weight[];
  const int expert = blockIdx.x;
  const int tid = threadIdx.x;
  if (expert >= experts) return;

  const __mt_bfloat16* source =
      weight + static_cast<size_t>(expert) * hidden_size;
  for (int col = tid; col < hidden_size; col += kRouterThreads) {
    expert_weight[col] = source[col];
  }
  __syncthreads();

  if (tid < tokens) {
    const __mt_bfloat16* token_hidden = hidden + tid * hidden_size;
    float accum = 0.0f;
    constexpr int kVec = 16;
    const int vec_end = hidden_size - (hidden_size % kVec);
    for (int base = 0; base < vec_end; base += kVec) {
      float xv[kVec];
      float wv[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        xv[i] = static_cast<float>(token_hidden[base + i]);
        wv[i] = static_cast<float>(expert_weight[base + i]);
      }
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        accum += xv[i] * wv[i];
      }
    }
    for (int col = vec_end; col < hidden_size; ++col) {
      accum += static_cast<float>(token_hidden[col]) *
               static_cast<float>(expert_weight[col]);
    }
    output[tid * experts + expert] = accum;
  }
}

inline void launch_router_gemm(
    const __mt_bfloat16* hidden,
    const __mt_bfloat16* weight,
    float* output,
    int tokens,
    int experts,
    int hidden_size,
    musaStream_t stream) {
  if (tokens <= 0 || tokens > kRouterMaxTokens || experts <= 0 ||
      hidden_size <= 0) {
    throw std::invalid_argument("invalid router GEMM shape");
  }
  const int shared_bytes = hidden_size * sizeof(__mt_bfloat16);
  router_gemm_kernel<<<experts, kRouterThreads, shared_bytes, stream>>>(
      hidden, weight, output, tokens, experts, hidden_size);
}

}  // namespace k32::router