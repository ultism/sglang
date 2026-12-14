#pragma once

#include "w4a8_grouped_m16_n64.cuh"

namespace k32::m16_n64 {

// K-split decode variant: more CTAs for one/few active experts.  Each CTA
// computes a contiguous K range into a private partial plane; a follow-up
// reduction sums the planes.
__global__ __launch_bounds__(128) void w4a8_grouped_m16_n64_ksplit_kernel(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* partial_output, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int experts, int n_total, int k_total,
    int k_split, int max_padded) {
  constexpr int M = 16;
  constexpr int N = 64;
  constexpr int K_ATOM = 32;
  constexpr TCE::Major kMajorA = TCE::Major::K;
  constexpr TCE::Major kMajorB = TCE::Major::K;
  using MmaOp = MP31_16x64x32_F32E4M3E4M3_SS<kMajorA, kMajorB>;
  using TiledMma = TiledMMA<MMA_Atom<MmaOp>, Layout<Shape<_1, _1, _1>>>;
  using SmemLayoutA = decltype(
      MP31::SQMMA::make_canonical_gemm_smem_atom_layout<
          Element, kMajorA, Int<M>, Int<K_ATOM>>());
  using SmemLayoutB = decltype(
      MP31::SQMMA::make_canonical_gemm_smem_atom_layout<
          Element, kMajorB, Int<N>, Int<K_ATOM>>());

  __shared__ Element __attribute__((aligned(256))) smem_a_plain[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b_plain[N * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_a[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b[N * K_ATOM];
  __shared__ float __attribute__((aligned(256))) smem_scale_a[M];
  __shared__ float __attribute__((aligned(256))) smem_scale_w[N];
  __shared__ float __attribute__((aligned(256))) smem_output[M * N];

  const int split = blockIdx.x % k_split;
  const Task task = tasks[blockIdx.x / k_split];
  if (task.expert < 0) return;
  const int expert = task.expert;
  const int tile_m = task.m_tile * M;
  const int tile_n = task.n_tile * N;
  const int valid_rows = min(M, expert_rows[expert] - tile_m);
  const int input_row_base = input_row_offsets[expert] + tile_m;
  const int blocks = k_total / K_ATOM;
  const int blocks_per_split = blocks / k_split;
  const int block_begin = split * blocks_per_split;
  const int block_end = block_begin + blocks_per_split;
  const uint8_t* expert_w =
      packed_w + static_cast<size_t>(expert) * n_total * (k_total / 2);
  const float* expert_w_scale =
      w_scale + static_cast<size_t>(expert) * n_total * blocks;

  Tensor s_a_plain = make_tensor(make_smem_ptr(&smem_a_plain[0]),
                                 make_shape(Int<M>{}, Int<K_ATOM>{}),
                                 GenRowMajor{});
  Tensor s_b_plain = make_tensor(make_smem_ptr(&smem_b_plain[0]),
                                 make_shape(Int<N>{}, Int<K_ATOM>{}),
                                 GenRowMajor{});
  Tensor s_a = make_tensor(make_smem_ptr(&smem_a[0]), SmemLayoutA{});
  Tensor s_b = make_tensor(make_smem_ptr(&smem_b[0]), SmemLayoutB{});
  auto tiled_copy =
      make_tiled_copy(Copy_Atom<DefaultCopy, Element>{},
                      Layout<Shape<_16, _8>>{}, Layout<Shape<_1, _1>>{});
  auto thread_copy = tiled_copy.get_thread_slice(threadIdx.x);
  TiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_thread_slice(threadIdx.x);
  Tensor fragment_a = thread_mma.make_fragment_A(thread_mma.partition_A(s_a));
  Tensor fragment_b = thread_mma.make_fragment_B(thread_mma.partition_B(s_b));
  auto accumulator = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto partial = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  clear(accumulator);

  for (int block = block_begin; block < block_end; ++block) {
    const int k_offset = block * K_ATOM;
    for (int index = threadIdx.x; index < M * K_ATOM; index += blockDim.x) {
      const int row = index / K_ATOM;
      const int lane = index % K_ATOM;
      if (row < valid_rows) {
        smem_a_plain[index].storage =
            a_q[(input_row_base + row) * k_total + k_offset + lane];
      } else {
        smem_a_plain[index].storage = 0;
      }
    }
    // One packed byte holds two adjacent K elements.  Decode it once and
    // write the pair together instead of loading/converting it twice.
    constexpr int K_PAIRS = K_ATOM / 2;
    for (int index = threadIdx.x; index < N * K_PAIRS;
         index += blockDim.x) {
      const int row = index / K_PAIRS;
      const int pair = index % K_PAIRS;
      const uint8_t packed =
          expert_w[(tile_n + row) * (k_total / 2) + k_offset / 2 + pair];
      smem_b_plain[row * K_ATOM + pair * 2].storage =
          e2m1_to_e4m3_bits_fast(packed & 0x0f);
      smem_b_plain[row * K_ATOM + pair * 2 + 1].storage =
          e2m1_to_e4m3_bits_fast(packed >> 4);
    }
    for (int index = threadIdx.x; index < M; index += blockDim.x) {
      smem_scale_a[index] = index < valid_rows
          ? a_scale[(input_row_base + index) * blocks + block] : 0.0f;
    }
    for (int index = threadIdx.x; index < N; index += blockDim.x) {
      smem_scale_w[index] =
          expert_w_scale[(tile_n + index) * blocks + block];
    }
    __syncthreads();
    copy(tiled_copy, thread_copy.partition_S(s_a_plain),
         thread_copy.partition_D(s_a));
    copy(tiled_copy, thread_copy.partition_S(s_b_plain),
         thread_copy.partition_D(s_b));
    __syncthreads();

    clear(partial);
    gemm(tiled_mma, fragment_a, fragment_b, partial);
    mate::warpsquad_commit_batch();
    mate::warpsquad_wait();

    Tensor scale_a = make_tensor(
        make_smem_ptr(smem_scale_a), make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<1>{}, Int<0>{}));
    Tensor scale_w = make_tensor(
        make_smem_ptr(smem_scale_w), make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<0>{}, Int<1>{}));
    Tensor fragment_scale_a = thread_mma.partition_C(scale_a);
    Tensor fragment_scale_w = thread_mma.partition_C(scale_w);
    MUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < size(accumulator); ++index) {
      accumulator(index) += partial(index) * fragment_scale_a(index) *
                            fragment_scale_w(index);
    }
    __syncthreads();
  }

  Tensor staged_output = make_tensor(
      make_smem_ptr(smem_output), make_shape(Int<M>{}, Int<N>{}),
      GenRowMajor{});
  copy(accumulator, thread_mma.partition_C(staged_output));
  __syncthreads();
  const int output_row_base = output_row_offsets[expert] + tile_m;
  for (int index = threadIdx.x; index < valid_rows * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index % N;
    partial_output[
        (split * max_padded + output_row_base + row) * n_total + tile_n + column] =
        smem_output[index];
  }
  (void)experts;
}

__global__ void w4a8_ksplit_reduce_kernel(
    const float* __restrict__ partial,
    float* __restrict__ output,
    const int* __restrict__ expert_rows,
    const int* __restrict__ output_row_offsets,
    int experts,
    int n_total,
    int k_split,
    int max_padded) {
  const int max_rows = max_padded / experts;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = experts * max_rows * n_total;
  if (index >= total) return;
  const int expert = index / (max_rows * n_total);
  const int remainder = index - expert * max_rows * n_total;
  const int row = remainder / n_total;
  const int column = remainder - row * n_total;
  if (row >= expert_rows[expert]) return;
  const int output_row = output_row_offsets[expert] + row;
  float sum = 0.0f;
  for (int split = 0; split < k_split; ++split) {
    sum += partial[(split * max_padded + output_row) * n_total + column];
  }
  output[output_row * n_total + column] = sum;
}

inline void launch_m16_n64_ksplit(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* partial, float* output,
    const int* expert_rows, const int* input_row_offsets,
    const int* output_row_offsets, const Task* tasks, int task_count,
    int experts, int n_total, int k_total, int k_split, int max_padded,
    musaStream_t stream, bool skip_reduce = false) {
  if (n_total <= 0 || n_total % 64 != 0 || k_total % 32 != 0 ||
      experts <= 0 || task_count < 0 || k_split <= 0 ||
      (k_total / 32) % k_split != 0) {
    throw std::invalid_argument("invalid K-split M16/N64 grouped shape");
  }
  if (task_count > 0) {
    w4a8_grouped_m16_n64_ksplit_kernel
        <<<task_count * k_split, 128, 0, stream>>>(
            a_q, packed_w, a_scale, w_scale, partial, expert_rows,
            input_row_offsets, output_row_offsets, tasks, experts, n_total,
            k_total, k_split, max_padded);
    if (!skip_reduce) {
        const int max_rows = max_padded / experts;
        const int total = experts * max_rows * n_total;
        w4a8_ksplit_reduce_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            partial, output, expert_rows, output_row_offsets, experts, n_total,
            k_split, max_padded);
    }
  }
}


}  // namespace k32::m16_n64
