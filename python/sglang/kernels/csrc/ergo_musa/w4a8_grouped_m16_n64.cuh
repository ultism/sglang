#pragma once

#include "w4a8_grouped_variable_m.cuh"

namespace k32::m16_n64 {

using Element = k32::grouped_contiguous::Element;
using Task = k32::grouped_contiguous::Task;
using namespace mute;

// Native MP31_16x64x32_F32E4M3E4M3_SS. Both the task map and this kernel use
// N=64; no fallback to M16/N128 and no mixed-expert B tile is allowed.
template <bool FUSE_RELU2_QUANT = false>
__global__ __launch_bounds__(128) void w4a8_grouped_m16_n64_kernel(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* output, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int experts, int n_total, int k_total,
    uint8_t* relu2_q = nullptr, float* relu2_scales = nullptr) {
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
  __shared__ float warp_values[4][32];
  __shared__ float warp_scale[4];

  const Task task = tasks[blockIdx.x];
  if (task.expert < 0) return;
  const int expert = task.expert;
  const int tile_m = task.m_tile * M;
  const int tile_n = task.n_tile * N;
  const int valid_rows = min(M, expert_rows[expert] - tile_m);
  const int input_row_base = input_row_offsets[expert] + tile_m;
  const int blocks = k_total / K_ATOM;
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

  for (int block = 0; block < blocks; ++block) {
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
          expert_w_scale[block * n_total + tile_n + index];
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
  if constexpr (FUSE_RELU2_QUANT) {
    // W13 epilogue: round to BF16, apply ReLU^2, then MXFP8-quantize each
    // K32 group.  This matches relu2_mxfp8_packed_noact, but avoids the
    // FP32 global-memory round trip.
    constexpr int kGroupsPerRow = N / 32;
    const int groups = n_total / 32;
    const int total_groups = valid_rows * kGroupsPerRow;
    const int iterations = (total_groups + 3) / 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int it = 0; it < iterations; ++it) {
      const int group_index = warp + it * 4;
      const bool active = group_index < total_groups;
      const int row = active ? group_index / kGroupsPerRow : 0;
      const int group_in_tile =
          active ? group_index - row * kGroupsPerRow : 0;
      const int column = group_in_tile * 32 + lane;
      warp_values[warp][lane] =
          active ? ergo_musa::ergo_relu2_bf16(smem_output[row * N + column])
                 : 0.0f;
      __syncthreads();
      if (lane == 0) {
        float absmax = ergo_musa::kErgoAmaxFloor;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          absmax = fmaxf(absmax, fabsf(warp_values[warp][i]));
        }
        const float scale = absmax * (1.0f / ergo_musa::kErgoFp8Max);
        warp_scale[warp] = scale;
        if (active) {
          relu2_scales[(output_row_base + row) * groups + tile_n / 32 +
                       group_in_tile] = scale;
        }
      }
      __syncthreads();
      if (active) {
        relu2_q[(output_row_base + row) * n_total + tile_n + column] =
            __musa_cvt_float_to_fp8(
                warp_values[warp][lane] * (1.0f / warp_scale[warp]),
                __MT_SATFINITE, __MT_E4M3);
      }
    }
  } else {
    for (int index = threadIdx.x; index < valid_rows * N; index += blockDim.x) {
      const int row = index / N;
      const int column = index % N;
      output[(output_row_base + row) * n_total + tile_n + column] =
          smem_output[index];
    }
  }
  (void)experts;
}

inline void launch_m16_n64(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* output, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int task_count, int experts, int n_total, int k_total) {
  if (n_total <= 0 || n_total % 64 != 0 || k_total % 32 != 0 ||
      experts <= 0 || task_count < 0) {
    throw std::invalid_argument("invalid M16/N64 grouped shape");
  }
  if (task_count > 0) {
    w4a8_grouped_m16_n64_kernel<<<task_count, 128>>>(
        a_q, packed_w, a_scale, w_scale, output, expert_rows,
        input_row_offsets, output_row_offsets, tasks, experts, n_total, k_total);
  }
}

inline void launch_m16_n64_relu2_mxfp8(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, uint8_t* relu2_q, float* relu2_scales,
    const int* expert_rows, const int* input_row_offsets,
    const int* output_row_offsets, const Task* tasks, int task_count,
    int experts, int n_total, int k_total) {
  if (n_total <= 0 || n_total % 64 != 0 || k_total % 32 != 0 ||
      experts <= 0 || task_count < 0) {
    throw std::invalid_argument("invalid M16/N64 grouped shape");
  }
  if (task_count > 0) {
    w4a8_grouped_m16_n64_kernel<true><<<task_count, 128>>>(
        a_q, packed_w, a_scale, w_scale, nullptr, expert_rows,
        input_row_offsets, output_row_offsets, tasks, experts, n_total,
        k_total, relu2_q, relu2_scales);
  }
}

}  // namespace k32::m16_n64
