#pragma once

#include "w4a8_k32_common.hpp"

#include <mute/tensor.hpp>
#include <mute/atom/copy_atom.hpp>
#include <mute/atom/mma_atom.hpp>
#include <mute/atom/mma_traits_mp31_sqmma.hpp>
#include <mate/common/mma_mp31_sqmma.hpp>

namespace k32::grouped_contiguous {

using Element = mute::float_e4m3_t;
using namespace mute;

static constexpr int TILE_M = 128;
static constexpr int TILE_N = 128;
static constexpr int K_ATOM = 32;
static constexpr TCE::Major kMajorA = TCE::Major::K;
static constexpr TCE::Major kMajorB = TCE::Major::K;

struct Task {
  int expert;
  int m_tile;
  int n_tile;
};

// task = (expert, M tile, N tile). Activations and A scales use compact valid
// expert rows; output uses independently declared per-expert padded offsets.
// Ragged A rows and A scales are masked before SQMMA, and only valid rows are
// stored. Padding output is never written by this kernel.
__global__ __launch_bounds__(128) void w4a8_grouped_contiguous_kernel(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* output, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int experts, int n_total, int k_total) {
  using MmaOp = MP31_128x128x32_F32E4M3E4M3_SS<kMajorA, kMajorB>;
  using TiledMma = TiledMMA<MMA_Atom<MmaOp>, Layout<Shape<_1, _1, _1>>>;
  using SmemLayoutA = decltype(
      MP31::SQMMA::make_canonical_gemm_smem_atom_layout<
          Element, kMajorA, Int<TILE_M>, Int<K_ATOM>>());
  using SmemLayoutB = decltype(
      MP31::SQMMA::make_canonical_gemm_smem_atom_layout<
          Element, kMajorB, Int<TILE_N>, Int<K_ATOM>>());

  __shared__ Element __attribute__((aligned(256))) smem_a_plain[TILE_M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b_plain[TILE_N * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_a[TILE_M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b[TILE_N * K_ATOM];
  __shared__ float __attribute__((aligned(256))) smem_scale_a[TILE_M];
  __shared__ float __attribute__((aligned(256))) smem_scale_w[TILE_N];
  // Audit-friendly output staging avoids any wide vector store into a ragged
  // tail. It is only one output tile, not a global K32 partial.
  __shared__ float __attribute__((aligned(256))) smem_output[TILE_M * TILE_N];

  const Task task = tasks[blockIdx.x];
  const int expert = task.expert;
  const int tile_m = task.m_tile * TILE_M;
  const int tile_n = task.n_tile * TILE_N;
  const int valid_rows = min(TILE_M, expert_rows[expert] - tile_m);
  const int input_row_base = input_row_offsets[expert] + tile_m;
  const int blocks = k_total / K_ATOM;
  const uint8_t* expert_w =
      packed_w + static_cast<size_t>(expert) * n_total * (k_total / 2);
  const float* expert_w_scale =
      w_scale + static_cast<size_t>(expert) * n_total * blocks;

  Tensor s_a_plain = make_tensor(make_smem_ptr(&smem_a_plain[0]),
                                 make_shape(Int<TILE_M>{}, Int<K_ATOM>{}),
                                 GenRowMajor{});
  Tensor s_b_plain = make_tensor(make_smem_ptr(&smem_b_plain[0]),
                                 make_shape(Int<TILE_N>{}, Int<K_ATOM>{}),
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
  auto accumulator = partition_fragment_C(
      tiled_mma, make_shape(Int<TILE_M>{}, Int<TILE_N>{}));
  auto partial = partition_fragment_C(
      tiled_mma, make_shape(Int<TILE_M>{}, Int<TILE_N>{}));
  clear(accumulator);

  for (int block = 0; block < blocks; ++block) {
    const int k_offset = block * K_ATOM;
    for (int index = threadIdx.x; index < TILE_M * K_ATOM;
         index += blockDim.x) {
      const int row = index / K_ATOM;
      const int lane = index % K_ATOM;
      if (row < valid_rows) {
        smem_a_plain[index].storage =
            a_q[(input_row_base + row) * k_total + k_offset + lane];
      } else {
        smem_a_plain[index].storage = 0;  // E4M3 +0 for invalid M rows
      }
    }
    for (int index = threadIdx.x; index < TILE_N * K_ATOM;
         index += blockDim.x) {
      const int row = index / K_ATOM;
      const int lane = index % K_ATOM;
      const int column = k_offset + lane;
      const uint8_t packed =
          expert_w[(tile_n + row) * (k_total / 2) + column / 2];
      smem_b_plain[index].storage =
          e2m1_to_e4m3_bits(nibble(packed, column));
    }
    for (int index = threadIdx.x; index < TILE_M; index += blockDim.x) {
      smem_scale_a[index] =
          index < valid_rows
              ? a_scale[(input_row_base + index) * blocks + block]
              : 0.0f;
    }
    for (int index = threadIdx.x; index < TILE_N; index += blockDim.x) {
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
        make_smem_ptr(smem_scale_a), make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
        make_stride(Int<1>{}, Int<0>{}));
    Tensor scale_w = make_tensor(
        make_smem_ptr(smem_scale_w), make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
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
      make_smem_ptr(smem_output), make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
      GenRowMajor{});
  copy(accumulator, thread_mma.partition_C(staged_output));
  __syncthreads();

  const int output_row_base = output_row_offsets[expert] + tile_m;
  for (int index = threadIdx.x; index < valid_rows * TILE_N;
       index += blockDim.x) {
    const int row = index / TILE_N;
    const int column = index % TILE_N;
    output[(output_row_base + row) * n_total + tile_n + column] =
        smem_output[index];
  }
  (void)experts;  // Rows/offsets are trusted host metadata for this probe.
}

inline void launch_grouped(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* output, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int task_count, int experts, int n_total, int k_total) {
  if (n_total <= 0 || n_total % TILE_N != 0 || k_total <= 0 ||
      k_total % K_ATOM != 0 || experts <= 0 || task_count < 0) {
    throw std::invalid_argument("invalid grouped-contiguous launch shape");
  }
  // task_count==0 is supported by the host without a zero-sized grid launch.
  if (task_count > 0) {
    w4a8_grouped_contiguous_kernel<<<task_count, 128>>>(
        a_q, packed_w, a_scale, w_scale, output, expert_rows,
        input_row_offsets, output_row_offsets, tasks, experts, n_total,
        k_total);
  }
}

}  // namespace k32::grouped_contiguous
