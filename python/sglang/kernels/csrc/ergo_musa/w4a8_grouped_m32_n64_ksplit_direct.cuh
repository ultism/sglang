#pragma once

// Production M32N64 direct-canonical K-split for 17..32 valid rows.
// One task reads the expert weight tile once instead of rereading it for two
// M16 tasks.  Keep per-K32 A/W scale semantics and the M16 K-split ABI.

#include "w4a8_grouped_m16_n64_ksplit_direct.cuh"

namespace k32::m32_n64_direct {

using Element = k32::grouped_contiguous::Element;
using Task = k32::grouped_contiguous::Task;
using namespace mute;

__global__ __launch_bounds__(128, 6) void w4a8_grouped_m32_n64_ksplit_direct_kernel(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* partial_output, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int experts, int n_total, int k_total, int k_split,
    int max_padded, int row_min, int row_max) {
  constexpr int M = 32;
  constexpr int N = 64;
  constexpr int K_ATOM = 32;
  constexpr TCE::Major kMajorA = TCE::Major::K;
  constexpr TCE::Major kMajorB = TCE::Major::K;
  using MmaOp = MP31_32x64x32_F32E4M3E4M3_SS<kMajorA, kMajorB>;
  using TiledMma = TiledMMA<MMA_Atom<MmaOp>, Layout<Shape<_1, _1, _1>>>;
  using SmemLayoutA = decltype(
      MP31::SQMMA::make_canonical_gemm_smem_atom_layout<
          Element, kMajorA, Int<M>, Int<K_ATOM>>());
  using SmemLayoutB = decltype(
      MP31::SQMMA::make_canonical_gemm_smem_atom_layout<
          Element, kMajorB, Int<N>, Int<K_ATOM>>());

  __shared__ Element __attribute__((aligned(256))) smem_a0[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_a1[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b0[N * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b1[N * K_ATOM];
  __shared__ float __attribute__((aligned(256))) smem_scale_a0[M];
  __shared__ float __attribute__((aligned(256))) smem_scale_a1[M];
  __shared__ float __attribute__((aligned(256))) smem_scale_w0[N];
  __shared__ float __attribute__((aligned(256))) smem_scale_w1[N];
  __shared__ float __attribute__((aligned(256))) smem_output[M * N];
  __shared__ uint16_t __attribute__((aligned(16))) pair_lut256[256];

  const int split = blockIdx.x % k_split;
  const Task task = tasks[blockIdx.x / k_split];
  if (task.expert < 0) return;
  const int expert = task.expert;
  const int expert_row_count = expert_rows[expert];
  if (expert_row_count < row_min || expert_row_count > row_max) return;
  const int tile_m = task.m_tile * M;
  const int tile_n = task.n_tile * N;
  const int valid_rows = max(0, min(M, expert_rows[expert] - tile_m));
  if (valid_rows == 0) return;
  const int input_row_base = input_row_offsets[expert] + tile_m;

  constexpr uint8_t kLut[16] = {
      0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c,
      0x80, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8, 0xcc,
  };
  for (int index = threadIdx.x; index < 256; index += blockDim.x) {
    pair_lut256[index] = static_cast<uint16_t>(kLut[index & 0x0f]) |
        (static_cast<uint16_t>(kLut[index >> 4]) << 8);
  }
  __syncthreads();

  const int blocks = k_total / K_ATOM;
  const int blocks_per_split = blocks / k_split;
  const int block_begin = split * blocks_per_split;
  const int block_end = block_begin + blocks_per_split;
  const uint8_t* expert_w =
      packed_w + static_cast<size_t>(expert) * n_total * (k_total / 2);
  const float* expert_w_scale =
      w_scale + static_cast<size_t>(expert) * n_total * blocks;

  Tensor s_a0 = make_tensor(make_smem_ptr(&smem_a0[0]), SmemLayoutA{});
  Tensor s_a1 = make_tensor(make_smem_ptr(&smem_a1[0]), SmemLayoutA{});
  Tensor s_b0 = make_tensor(make_smem_ptr(&smem_b0[0]), SmemLayoutB{});
  Tensor s_b1 = make_tensor(make_smem_ptr(&smem_b1[0]), SmemLayoutB{});
  TiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_thread_slice(threadIdx.x);
  Tensor fragment_a0 = thread_mma.make_fragment_A(thread_mma.partition_A(s_a0));
  Tensor fragment_a1 = thread_mma.make_fragment_A(thread_mma.partition_A(s_a1));
  Tensor fragment_b0 = thread_mma.make_fragment_B(thread_mma.partition_B(s_b0));
  Tensor fragment_b1 = thread_mma.make_fragment_B(thread_mma.partition_B(s_b1));
  auto accumulator = partition_fragment_C(
      tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto partial0 = partition_fragment_C(
      tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto partial1 = partition_fragment_C(
      tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  clear(accumulator);

  Tensor scale_a_layout0 = make_tensor(
      make_smem_ptr(smem_scale_a0), make_shape(Int<M>{}, Int<N>{}),
      make_stride(Int<1>{}, Int<0>{}));
  Tensor scale_a_layout1 = make_tensor(
      make_smem_ptr(smem_scale_a1), make_shape(Int<M>{}, Int<N>{}),
      make_stride(Int<1>{}, Int<0>{}));
  Tensor scale_w_layout0 = make_tensor(
      make_smem_ptr(smem_scale_w0), make_shape(Int<M>{}, Int<N>{}),
      make_stride(Int<0>{}, Int<1>{}));
  Tensor scale_w_layout1 = make_tensor(
      make_smem_ptr(smem_scale_w1), make_shape(Int<M>{}, Int<N>{}),
      make_stride(Int<0>{}, Int<1>{}));
  Tensor fragment_scale_a0 = thread_mma.partition_C(scale_a_layout0);
  Tensor fragment_scale_a1 = thread_mma.partition_C(scale_a_layout1);
  Tensor fragment_scale_w0 = thread_mma.partition_C(scale_w_layout0);
  Tensor fragment_scale_w1 = thread_mma.partition_C(scale_w_layout1);

  for (int block = block_begin; block < block_end; block += 2) {
    const int k_offset0 = block * K_ATOM;
    const int k_offset1 = (block + 1) * K_ATOM;

    // 64 lanes per K32 atom, one 16B LDGSTS per lane.
    {
      const int atom = threadIdx.x / 64;
      const int lane = threadIdx.x % 64;
      const int row = lane / 2;
      const int k_half = (lane & 1) * 16;
      auto* destination = atom == 0
          ? &s_a0(row, k_half).storage
          : &s_a1(row, k_half).storage;
      if (row < valid_rows) {
        const int k_offset = atom == 0 ? k_offset0 : k_offset1;
        const uint8_t* source = a_q +
            (input_row_base + row) * k_total + k_offset + k_half;
        MP31_LDGSTS<mute::uint128_t>::copy(
            *reinterpret_cast<const mute::uint128_t*>(source),
            *reinterpret_cast<mute::uint128_t*>(destination));
      } else {
        *reinterpret_cast<mute::uint128_t*>(destination) =
            mute::uint128_t{};
      }
    }

    {
      const int row = threadIdx.x / 2;
      const int atom = threadIdx.x & 1;
      const int k_offset = atom == 0 ? k_offset0 : k_offset1;
      const uint8_t* source = expert_w +
          (tile_n + row) * (k_total / 2) + k_offset / 2;
      const mute::uint128_t raw =
          *reinterpret_cast<const mute::uint128_t*>(source);
      const uint32_t* raw_words = reinterpret_cast<const uint32_t*>(&raw);
      auto tensor_b = atom == 0 ? s_b0 : s_b1;
      MUTLASS_PRAGMA_UNROLL
      for (int word = 0; word < 4; ++word) {
        uint32_t lo_word, hi_word;
        m16_n64_direct::decode_pair_words(
            pair_lut256, raw_words[word], lo_word, hi_word);
        const int k_base = word * 8;
        *reinterpret_cast<uint32_t*>(&tensor_b(row, k_base).storage) = lo_word;
        *reinterpret_cast<uint32_t*>(&tensor_b(row, k_base + 4).storage) =
            hi_word;
      }
    }

    if (threadIdx.x < 64) {
      const int atom = threadIdx.x / 32;
      const int row = threadIdx.x % 32;
      const int block_index = atom == 0 ? block : block + 1;
      const float value = row < valid_rows
          ? a_scale[(input_row_base + row) * blocks + block_index]
          : 0.0f;
      (atom == 0 ? smem_scale_a0 : smem_scale_a1)[row] = value;
    }
    {
      const int atom = threadIdx.x / N;
      const int column = threadIdx.x % N;
      const int block_index = atom == 0 ? block : block + 1;
      (atom == 0 ? smem_scale_w0 : smem_scale_w1)[column] =
          expert_w_scale[block_index * n_total + tile_n + column];
    }

    mute::ldgsts_wait();
    __syncthreads();

    clear(partial0);
    gemm(tiled_mma, fragment_a0, fragment_b0, partial0);
    mate::warpsquad_commit_batch();
    clear(partial1);
    gemm(tiled_mma, fragment_a1, fragment_b1, partial1);
    mate::warpsquad_commit_batch();

    mate::warpsquad_wait<1>();
    MUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < size(accumulator); ++index) {
      accumulator(index) += partial0(index) * fragment_scale_a0(index) *
                            fragment_scale_w0(index);
    }
    mate::warpsquad_wait<0>();
    MUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < size(accumulator); ++index) {
      accumulator(index) += partial1(index) * fragment_scale_a1(index) *
                            fragment_scale_w1(index);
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
        (split * max_padded + output_row_base + row) * n_total +
        tile_n + column] = smem_output[index];
  }
  (void)experts;
}

inline void launch_m32_n64_ksplit_direct(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* partial, float* output,
    const int* expert_rows, const int* input_row_offsets,
    const int* output_row_offsets, const Task* tasks, int task_count,
    int experts, int n_total, int k_total, int k_split, int max_padded,
    musaStream_t stream, bool skip_reduce, int row_min = 0,
    int row_max = 0x7fffffff) {
  if (n_total <= 0 || n_total % 64 != 0 || k_total % 32 != 0 ||
      experts <= 0 || task_count < 0 || k_split <= 0 ||
      (k_total / 32) % k_split != 0 ||
      ((k_total / 32) / k_split) % 2 != 0) {
    throw std::invalid_argument("invalid M32 direct-canonical K-split shape");
  }
  if (task_count == 0) return;
  w4a8_grouped_m32_n64_ksplit_direct_kernel
      <<<task_count * k_split, 128, 0, stream>>>(
          a_q, packed_w, a_scale, w_scale, partial, expert_rows,
          input_row_offsets, output_row_offsets, tasks, experts, n_total,
          k_total, k_split, max_padded, row_min, row_max);
  if (!skip_reduce) {
    const int max_rows = max_padded / experts;
    const int total = experts * max_rows * n_total;
    m16_n64::w4a8_ksplit_reduce_kernel
        <<<(total + 255) / 256, 256, 0, stream>>>(
            partial, output, expert_rows, output_row_offsets, experts,
            n_total, k_split, max_padded);
  }
}

}  // namespace k32::m32_n64_direct
