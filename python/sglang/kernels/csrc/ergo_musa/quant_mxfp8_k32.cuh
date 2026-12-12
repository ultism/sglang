#pragma once

// Plain dynamic per-K32 MXFP8 quantization (no activation).
//
// This is the W4A8 *input* quantization used before the routed W13 GEMM:
//   value = round_bf16(input[row, col])
//   scale[row, col/32] = max(abs(value_group), 1e-10) / 448
//   q[row, col] = satfinite_e4m3(value / scale)
//
// The non-gated ReLU^2 + quantization stage between W13 and W2 is a separate
// kernel (relu2_mxfp8_k32.cuh).

#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>

#include <cstdint>

namespace ergo_musa {

__device__ __forceinline__ float quant_round_bf16(float value) {
  return static_cast<float>(__mt_bfloat16(value));
}

__global__ void quant_mxfp8_k32_kernel(
    const float* input,
    uint8_t* q,
    float* scales,
    int rows,
    int width,
    const int* total_rows = nullptr,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  __shared__ float values[kActivationGroup];
  __shared__ float shared_scale;
  const int groups = width / kActivationGroup;
  const int row = blockIdx.x / groups;
  const int group = blockIdx.x % groups;
  const int column = group * kActivationGroup + threadIdx.x;
  if (row >= rows || threadIdx.x >= kActivationGroup) return;
  if (total_rows != nullptr && row >= *total_rows) return;
  if (counts != nullptr) {
    const int expert = row / max_rows_per_expert;
    const int slot = row - expert * max_rows_per_expert;
    if (slot >= counts[expert]) return;
  }

  const float value = quant_round_bf16(input[row * width + column]);
  values[threadIdx.x] = value;
  __syncthreads();

  if (threadIdx.x == 0) {
    float absmax = kErgoAmaxFloor;
    for (int lane = 0; lane < kActivationGroup; ++lane) {
      absmax = fmaxf(absmax, fabsf(values[lane]));
    }
    shared_scale = absmax * (1.0f / kErgoFp8Max);
    scales[row * groups + group] = shared_scale;
  }
  __syncthreads();

  q[row * width + column] = __musa_cvt_float_to_fp8(
      values[threadIdx.x] * (1.0f / shared_scale), __MT_SATFINITE, __MT_E4M3);
}

__global__ void quant_mxfp8_bf16_k32_kernel(
    const __mt_bfloat16* input,
    uint8_t* q,
    float* scales,
    int rows,
    int width,
    const int* total_rows = nullptr,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  __shared__ float values[kActivationGroup];
  __shared__ float shared_scale;
  const int groups = width / kActivationGroup;
  const int row = blockIdx.x / groups;
  const int group = blockIdx.x % groups;
  const int column = group * kActivationGroup + threadIdx.x;
  if (row >= rows || threadIdx.x >= kActivationGroup) return;
  if (total_rows != nullptr && row >= *total_rows) return;
  if (counts != nullptr) {
    const int expert = row / max_rows_per_expert;
    const int slot = row - expert * max_rows_per_expert;
    if (slot >= counts[expert]) return;
  }

  const float value = quant_round_bf16(static_cast<float>(input[row * width + column]));
  values[threadIdx.x] = value;
  __syncthreads();

  if (threadIdx.x == 0) {
    float absmax = kErgoAmaxFloor;
    for (int lane = 0; lane < kActivationGroup; ++lane) {
      absmax = fmaxf(absmax, fabsf(values[lane]));
    }
    shared_scale = absmax * (1.0f / kErgoFp8Max);
    scales[row * groups + group] = shared_scale;
  }
  __syncthreads();

  q[row * width + column] = __musa_cvt_float_to_fp8(
      values[threadIdx.x] * (1.0f / shared_scale), __MT_SATFINITE, __MT_E4M3);
}

inline void quant_mxfp8_bf16(
    const __mt_bfloat16* input,
    uint8_t* q,
    float* scales,
    int rows,
    int width,
    musaStream_t stream = 0,
    const int* total_rows = nullptr,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  const int groups = width / kActivationGroup;
  quant_mxfp8_bf16_k32_kernel<<<rows * groups, kActivationGroup, 0, stream>>>(
      input, q, scales, rows, width, total_rows, counts, max_rows_per_expert);
}

inline void quant_mxfp8(
    const float* input,
    uint8_t* q,
    float* scales,
    int rows,
    int width,
    musaStream_t stream = 0,
    const int* total_rows = nullptr,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  const int groups = width / kActivationGroup;
  quant_mxfp8_k32_kernel<<<rows * groups, kActivationGroup, 0, stream>>>(
      input, q, scales, rows, width, total_rows, counts, max_rows_per_expert);
}

}  // namespace ergo_musa