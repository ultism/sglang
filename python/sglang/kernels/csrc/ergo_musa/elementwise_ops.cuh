#pragma once

// Small memory-bound elementwise fusions used by the Ergo model body.
//
// These kernels remove repeated BF16<->FP32 casts and temporary tensors from
// RMSNorm, the learned residual blend, and the non-gated ReLU^2 activation.

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

namespace ergo_musa {

constexpr int kElementwiseThreads = 256;

template <typename InputT>
__global__ void rms_norm_fp32_kernel(
    const InputT* x,
    const float* weight,
    float* output,
    int width,
    float eps) {
  __shared__ float reduce[kElementwiseThreads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  float partial = 0.0f;
  for (int col = tid; col < width; col += kElementwiseThreads) {
    const float value = static_cast<float>(x[row * width + col]);
    partial += value * value;
  }
  reduce[tid] = partial;
  __syncthreads();
  for (int offset = kElementwiseThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) reduce[tid] += reduce[tid + offset];
    __syncthreads();
  }
  const float rstd = rsqrtf(reduce[0] / static_cast<float>(width) + eps);
  for (int col = tid; col < width; col += kElementwiseThreads) {
    const float value = static_cast<float>(x[row * width + col]);
    output[row * width + col] =
        __fmul_rn(__fmul_rn(value, rstd), weight[col]);
  }
}

inline void rms_norm_fp32(
    const void* x,
    const float* weight,
    float* output,
    int rows,
    int width,
    float eps,
    bool input_bf16,
    musaStream_t stream = 0) {
  if (rows == 0) return;
  if (input_bf16) {
    rms_norm_fp32_kernel<__mt_bfloat16>
        <<<rows, kElementwiseThreads, 0, stream>>>(
            static_cast<const __mt_bfloat16*>(x), weight, output, width, eps);
  } else {
    rms_norm_fp32_kernel<float><<<rows, kElementwiseThreads, 0, stream>>>(
        static_cast<const float*>(x), weight, output, width, eps);
  }
}

__global__ void residual_blend_kernel(
    const float* branch,
    const float* residual,
    const float* branch_coefficient,
    const float* residual_coefficient,
    float* output,
    int width) {
  const int row = blockIdx.x;
  for (int col = threadIdx.x; col < width; col += kElementwiseThreads) {
    output[row * width + col] = __fadd_rn(
        __fmul_rn(branch_coefficient[col], branch[row * width + col]),
        __fmul_rn(residual_coefficient[col], residual[row * width + col]));
  }
}

inline void residual_blend(
    const float* branch,
    const float* residual,
    const float* branch_coefficient,
    const float* residual_coefficient,
    float* output,
    int rows,
    int width,
    musaStream_t stream = 0) {
  if (rows == 0) return;
  residual_blend_kernel<<<rows, kElementwiseThreads, 0, stream>>>(
      branch, residual, branch_coefficient, residual_coefficient, output,
      width);
}

__global__ void relu2_bf16_kernel(
    const __mt_bfloat16* x,
    __mt_bfloat16* output,
    int64_t numel) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= numel) return;
  const float value = static_cast<float>(x[index]);
  const float activated = fmaxf(value, 0.0f);
  output[index] = __mt_bfloat16(activated * activated);
}

inline void relu2_bf16(
    const __mt_bfloat16* x,
    __mt_bfloat16* output,
    int64_t numel,
    musaStream_t stream = 0) {
  if (numel == 0) return;
  const int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  relu2_bf16_kernel<<<blocks, threads, 0, stream>>>(x, output, numel);
}

}  // namespace ergo_musa