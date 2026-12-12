#pragma once

// Ergo non-gated routed-expert activation + MXFP8 per-K32 quantization.
//
// Contract (matches SGLang Ergo quant path, non-gated ReLU^2):
//   up = round_bf16(input[row, col])                # W13 output is BF16
//   act = round_bf16(relu(up)^2)                    # BF16 ReLU-squared
//   scale[row, col/32] = max(abs(act_group), 1e-10) / 448
//   q[row, col] = satfinite_e4m3(act / scale)
//
// The input is float storage whose values are BF16-rounded on entry, so the
// W4A8 W13 kernel (FP32 output) can feed it directly without a separate
// rounding pass. This is the non-gated counterpart of the K3 SITU stage; it
// keeps the K3 dynamic FP32 amax/448 per-32 scale and RNE/SATFINITE E4M3
// encoding, but drops the gate branch and uses ReLU^2 instead of SiTU.

#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>

#include <cstdint>

namespace ergo_musa {

constexpr int kActivationGroup = 32;
constexpr float kErgoFp8Max = 448.0f;
// Upstream Ergo quant kernel uses tl.maximum(max(abs), 1e-10).
constexpr float kErgoAmaxFloor = 1.0e-10f;

__device__ __forceinline__ float ergo_round_bf16(float value) {
  return static_cast<float>(__mt_bfloat16(value));
}

__device__ __forceinline__ float ergo_relu2_bf16(float value) {
  const float x = ergo_round_bf16(value);
  const float y = fmaxf(x, 0.0f);
  return ergo_round_bf16(y * y);
}

// One 32-thread block owns one (row, K32 group).
// activated_out is diagnostic: float values that are exact BF16 results.
__global__ void relu2_mxfp8_k32_kernel(
    const float* up,
    float* activated_out,
    uint8_t* q,
    float* scales,
    int rows,
    int intermediate,
    const int* total_rows = nullptr,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  __shared__ float values[kActivationGroup];
  __shared__ float shared_scale;
  const int groups = intermediate / kActivationGroup;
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

  const float value = ergo_relu2_bf16(up[row * intermediate + column]);
  values[threadIdx.x] = value;
  if (activated_out != nullptr) {
    activated_out[row * intermediate + column] = value;
  }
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

  const float normalized = values[threadIdx.x] * (1.0f / shared_scale);
  q[row * intermediate + column] =
      __musa_cvt_float_to_fp8(normalized, __MT_SATFINITE, __MT_E4M3);
}

inline void relu2_mxfp8_k32(
    const float* up,
    float* activated_out,
    uint8_t* q,
    float* scales,
    int rows,
    int intermediate,
    musaStream_t stream = 0,
    const int* total_rows = nullptr,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  const int groups = intermediate / kActivationGroup;
  relu2_mxfp8_k32_kernel<<<rows * groups, kActivationGroup, 0, stream>>>(
      up, activated_out, q, scales, rows, intermediate, total_rows,
      counts, max_rows_per_expert);
}

inline void relu2_mxfp8_k32_noact(
    const float* up,
    uint8_t* q,
    float* scales,
    int rows,
    int intermediate,
    musaStream_t stream = 0,
    const int* total_rows = nullptr,
    const int* counts = nullptr,
    int max_rows_per_expert = 0) {
  const int groups = intermediate / kActivationGroup;
  relu2_mxfp8_k32_kernel<<<rows * groups, kActivationGroup, 0, stream>>>(
      up, nullptr, q, scales, rows, intermediate, total_rows,
      counts, max_rows_per_expert);
}

}  // namespace ergo_musa