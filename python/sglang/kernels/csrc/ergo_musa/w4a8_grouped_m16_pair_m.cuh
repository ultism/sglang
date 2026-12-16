#pragma once


namespace k32::m16_pair_m {

using Element = k32::grouped_contiguous::Element;
using Task = k32::grouped_contiguous::Task;
using namespace mute;

// One task covers one N64 block and up to two adjacent M16 tiles of the same
// expert. B/W decode is shared; A, partials and accumulators stay independent.
// Full pairs issue two SQMMAs before one commit/wait. An odd M-tail issues only
// its first SQMMA and never loads, computes or writes a fictitious second tile.
__global__ __launch_bounds__(128) void w4a8_grouped_m16_pair_m_kernel(
    const uint8_t* a_q, const uint8_t* packed_w, const float* a_scale,
    const float* w_scale, float* output, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int experts, int n_total, int k_total) {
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

  __shared__ Element __attribute__((aligned(256))) smem_a0_plain[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_a1_plain[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b_plain[N * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_a0[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_a1[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b[N * K_ATOM];
  __shared__ float __attribute__((aligned(256))) smem_scale_a0[M];
  __shared__ float __attribute__((aligned(256))) smem_scale_a1[M];
  __shared__ float __attribute__((aligned(256))) smem_scale_b[N];
  __shared__ float __attribute__((aligned(256))) smem_output0[M * N];
  __shared__ float __attribute__((aligned(256))) smem_output1[M * N];

  const Task task = tasks[blockIdx.x];
  if (task.expert < 0) return;
  const int expert = task.expert;
  // task.m_tile identifies an adjacent *pair* of M16 tiles.
  const int tile_m0 = task.m_tile * (2 * M);
  const int tile_m1 = tile_m0 + M;
  const int tile_n = task.n_tile * N;
  const int rows = expert_rows[expert];
  // counts_pairs rounds up to a full M32 pair, so a valid pair task can
  // start past the expert's real rows (e.g. counts=1 creates a second M16
  // tile at row 32).  Clamp before using the value in unsigned loop bounds
  // and predicates; a negative row count would otherwise wrap to a huge
  // unsigned bound and write/read out of bounds.
  const int valid_rows0 = max(0, min(M, rows - tile_m0));
  const int valid_rows1 = tile_m1 < rows ? min(M, rows - tile_m1) : 0;
  const bool has_second = valid_rows1 > 0;  // Uniform for every thread in a CTA.
  const int input_row_base0 = input_row_offsets[expert] + tile_m0;
  const int input_row_base1 = input_row_base0 + M;
  const int blocks = k_total / K_ATOM;
  const uint8_t* expert_w =
      packed_w + static_cast<size_t>(expert) * n_total * (k_total / 2);
  const float* expert_w_scale =
      w_scale + static_cast<size_t>(expert) * n_total * blocks;

  Tensor s_a0_plain = make_tensor(make_smem_ptr(&smem_a0_plain[0]),
      make_shape(Int<M>{}, Int<K_ATOM>{}), GenRowMajor{});
  Tensor s_a1_plain = make_tensor(make_smem_ptr(&smem_a1_plain[0]),
      make_shape(Int<M>{}, Int<K_ATOM>{}), GenRowMajor{});
  Tensor s_b_plain = make_tensor(make_smem_ptr(&smem_b_plain[0]),
      make_shape(Int<N>{}, Int<K_ATOM>{}), GenRowMajor{});
  Tensor s_a0 = make_tensor(make_smem_ptr(&smem_a0[0]), SmemLayoutA{});
  Tensor s_a1 = make_tensor(make_smem_ptr(&smem_a1[0]), SmemLayoutA{});
  Tensor s_b = make_tensor(make_smem_ptr(&smem_b[0]), SmemLayoutB{});
  auto tiled_copy =
      make_tiled_copy(Copy_Atom<DefaultCopy, Element>{},
                      Layout<Shape<_16, _8>>{}, Layout<Shape<_1, _1>>{});
  auto thread_copy = tiled_copy.get_thread_slice(threadIdx.x);
  TiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_thread_slice(threadIdx.x);
  Tensor fragment_a0 = thread_mma.make_fragment_A(thread_mma.partition_A(s_a0));
  Tensor fragment_a1 = thread_mma.make_fragment_A(thread_mma.partition_A(s_a1));
  Tensor fragment_b = thread_mma.make_fragment_B(thread_mma.partition_B(s_b));
  auto accumulator0 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto accumulator1 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto partial0 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto partial1 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  clear(accumulator0);
  clear(accumulator1);

  for (int block = 0; block < blocks; ++block) {
    const int k_offset = block * K_ATOM;
    for (int index = threadIdx.x; index < M * K_ATOM; index += blockDim.x) {
      const int row = index / K_ATOM;
      const int lane = index % K_ATOM;
      smem_a0_plain[index].storage = row < valid_rows0
          ? a_q[(input_row_base0 + row) * k_total + k_offset + lane] : 0;
      if (has_second) {
        smem_a1_plain[index].storage = row < valid_rows1
            ? a_q[(input_row_base1 + row) * k_total + k_offset + lane] : 0;
      }
    }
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
      smem_scale_a0[index] = index < valid_rows0
          ? a_scale[(input_row_base0 + index) * blocks + block] : 0.0f;
      if (has_second) {
        smem_scale_a1[index] = index < valid_rows1
            ? a_scale[(input_row_base1 + index) * blocks + block] : 0.0f;
      }
    }
    for (int index = threadIdx.x; index < N; index += blockDim.x) {
      smem_scale_b[index] = expert_w_scale[block * n_total + tile_n + index];
    }
    __syncthreads();

    copy(tiled_copy, thread_copy.partition_S(s_a0_plain),
         thread_copy.partition_D(s_a0));
    if (has_second) {
      copy(tiled_copy, thread_copy.partition_S(s_a1_plain),
           thread_copy.partition_D(s_a1));
    }
    copy(tiled_copy, thread_copy.partition_S(s_b_plain),
         thread_copy.partition_D(s_b));
    __syncthreads();

    clear(partial0);
    gemm(tiled_mma, fragment_a0, fragment_b, partial0);
    if (has_second) {
      clear(partial1);
      gemm(tiled_mma, fragment_a1, fragment_b, partial1);
    }
    mate::warpsquad_commit_batch();
    // The wait covers one SQMMA for a tail and both SQMMAs for a full pair.
    mate::warpsquad_wait();

    Tensor scale_a0 = make_tensor(
        make_smem_ptr(smem_scale_a0), make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<1>{}, Int<0>{}));
    Tensor scale_b = make_tensor(
        make_smem_ptr(smem_scale_b), make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<0>{}, Int<1>{}));
    Tensor fragment_scale_a0 = thread_mma.partition_C(scale_a0);
    Tensor fragment_scale_b = thread_mma.partition_C(scale_b);
    MUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < size(accumulator0); ++index) {
      accumulator0(index) += partial0(index) * fragment_scale_a0(index) *
                             fragment_scale_b(index);
    }
    if (has_second) {
      Tensor scale_a1 = make_tensor(
          make_smem_ptr(smem_scale_a1), make_shape(Int<M>{}, Int<N>{}),
          make_stride(Int<1>{}, Int<0>{}));
      Tensor fragment_scale_a1 = thread_mma.partition_C(scale_a1);
      MUTLASS_PRAGMA_UNROLL
      for (int index = 0; index < size(accumulator1); ++index) {
        accumulator1(index) += partial1(index) * fragment_scale_a1(index) *
                               fragment_scale_b(index);
      }
    }
    __syncthreads();
  }

  Tensor staged0 = make_tensor(make_smem_ptr(smem_output0),
      make_shape(Int<M>{}, Int<N>{}), GenRowMajor{});
  Tensor staged1 = make_tensor(make_smem_ptr(smem_output1),
      make_shape(Int<M>{}, Int<N>{}), GenRowMajor{});
  copy(accumulator0, thread_mma.partition_C(staged0));
  if (has_second) copy(accumulator1, thread_mma.partition_C(staged1));
  __syncthreads();
  const int output_row_base0 = output_row_offsets[expert] + tile_m0;
  const int output_row_base1 = output_row_base0 + M;
  for (int index = threadIdx.x; index < valid_rows0 * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index % N;
    output[(output_row_base0 + row) * n_total + tile_n + column] =
        smem_output0[index];
  }
  if (has_second) {
    for (int index = threadIdx.x; index < valid_rows1 * N; index += blockDim.x) {
      const int row = index / N;
      const int column = index % N;
      output[(output_row_base1 + row) * n_total + tile_n + column] =
          smem_output1[index];
    }
  }
  (void)experts;
}

}  // namespace k32::m16_pair_m
