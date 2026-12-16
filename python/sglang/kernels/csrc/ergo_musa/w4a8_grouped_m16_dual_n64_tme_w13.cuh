#pragma once

// Ergo W13 prefill: dual-N64 TME mainloop with a fused non-gated ReLU^2 and
// MXFP8 epilogue.  The supply path intentionally matches the serving-safe W2
// kernel: one async pipeline carries packed W plus both K-major W-scale tiles
// (2560B/K32), and K+1 is issued immediately after the current raw release.
// The epilogue keeps accumulators in SMEM and writes only BF16-rounded ReLU^2
// FP8 values and per-K32 scales, avoiding the FP32 W13 round trip.
#include "tme_weight_descriptor.hpp"
#include "w4a8_grouped_contiguous.cuh"
#include "relu2_mxfp8_k32.cuh"

#include <mutlass/pipeline/mp31_pipeline.hpp>
#include <mute/arch/copy_mp31.hpp>
#include <mute/arch/copy_mp31_tme.hpp>

#include <musa_fp8.h>

namespace k32::m16_dual_n64_tme_w13 {

using Element = k32::grouped_contiguous::Element;
using Task = k32::grouped_contiguous::Task;
using k32::tme_raw::WeightDescriptor;
using namespace mute;

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "W13 raw-pair preservation requires little-endian storage"
#endif

__device__ __forceinline__ void decode_raw_u32_words(
    const uint16_t* pair_lut256, uint32_t raw,
    uint32_t& lo_word, uint32_t& hi_word) {
  const uint16_t lo = static_cast<uint16_t>(raw & 0xffffu);
  const uint16_t hi = static_cast<uint16_t>(raw >> 16);
  lo_word = static_cast<uint32_t>(pair_lut256[lo & 0xff]) |
      (static_cast<uint32_t>(pair_lut256[lo >> 8]) << 16);
  hi_word = static_cast<uint32_t>(pair_lut256[hi & 0xff]) |
      (static_cast<uint32_t>(pair_lut256[hi >> 8]) << 16);
}

__global__ __launch_bounds__(128) void w4a8_grouped_m16_dual_n64_tme_w13_kernel(
    MUtensorDescriptor packed_w_desc, MUtensorDescriptor weight_scales_desc,
    const uint8_t* a_q, const float* a_scale, uint8_t* relu2_q,
    float* relu2_scales, const int* expert_rows,
    const int* input_row_offsets, const int* output_row_offsets,
    const Task* tasks, int experts, int n_total, int k_total) {
  constexpr int M = 16;
  constexpr int N = 64;
  constexpr int K_ATOM = 32;
  constexpr int RAW_BYTES = 2 * N * (K_ATOM / 2);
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

  __shared__ Element __attribute__((aligned(256))) smem_a[M * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b0[N * K_ATOM];
  __shared__ Element __attribute__((aligned(256))) smem_b1[N * K_ATOM];
  __shared__ float __attribute__((aligned(256))) smem_scale_a[M];
  __shared__ float __attribute__((aligned(256))) smem_scale_b0[N];
  __shared__ float __attribute__((aligned(256))) smem_scale_b1[N];
  __shared__ float __attribute__((aligned(256))) smem_output0[M * N];
  __shared__ float __attribute__((aligned(256))) smem_output1[M * N];
  __shared__ float __attribute__((aligned(256))) warp_values[4][32];
  __shared__ float __attribute__((aligned(256))) warp_scale[4];
  __shared__ uint8_t __attribute__((aligned(256))) raw_w[RAW_BYTES];
  __shared__ uint8_t __attribute__((aligned(16))) e2m1_lut[16];
  __shared__ uint16_t __attribute__((aligned(16))) pair_lut256[256];

  if (threadIdx.x < 16) {
    uint8_t value = 0;
    switch (threadIdx.x) {
      case 0: value = 0x00; break;
      case 1: value = 0x30; break;
      case 2: value = 0x38; break;
      case 3: value = 0x3c; break;
      case 4: value = 0x40; break;
      case 5: value = 0x44; break;
      case 6: value = 0x48; break;
      case 7: value = 0x4c; break;
      case 8: value = 0x80; break;
      case 9: value = 0xb0; break;
      case 10: value = 0xb8; break;
      case 11: value = 0xbc; break;
      case 12: value = 0xc0; break;
      case 13: value = 0xc4; break;
      case 14: value = 0xc8; break;
      case 15: value = 0xcc; break;
    }
    e2m1_lut[threadIdx.x] = value;
  }
  __syncthreads();
  for (int index = threadIdx.x; index < 256; index += blockDim.x) {
    pair_lut256[index] = static_cast<uint16_t>(e2m1_lut[index & 0x0f]) |
        (static_cast<uint16_t>(e2m1_lut[(index >> 4) & 0x0f]) << 8);
  }

  using RawPipeline = mutlass::Mp31PipelineTmeAsync<1>;
  mutlass::arch::allocate_async_barriers(RawPipeline::NumBarriers);
  RawPipeline::Params raw_params;
  raw_params.transaction_bytes = RAW_BYTES + 2 * N * static_cast<int>(sizeof(float));
  static_assert(RAW_BYTES + 2 * N * sizeof(float) == 2560,
                "packed W plus B0/B1 W scales share one 2560B transaction");
  raw_params.num_consumers = 4;
  raw_params.num_producers = 1;
  RawPipeline raw_pipeline(raw_params);
  auto raw_write = mutlass::make_producer_start_state<RawPipeline>();
  RawPipeline::PipelineState raw_read;
  __syncthreads();

  const Task task = tasks[blockIdx.x];
  if (task.expert < 0) return;
  const int expert = task.expert;
  const int tile_m = task.m_tile * M;
  const int tile_n = task.n_tile * (2 * N);
  const int valid_rows = max(0, min(M, expert_rows[expert] - tile_m));
  const int input_row_base = input_row_offsets[expert] + tile_m;
  const int output_row_base = output_row_offsets[expert] + tile_m;
  const int blocks = k_total / K_ATOM;

  Tensor s_a = make_tensor(make_smem_ptr(&smem_a[0]), SmemLayoutA{});
  Tensor s_b0 = make_tensor(make_smem_ptr(&smem_b0[0]), SmemLayoutB{});
  Tensor s_b1 = make_tensor(make_smem_ptr(&smem_b1[0]), SmemLayoutB{});
  TiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_thread_slice(threadIdx.x);
  Tensor fragment_a = thread_mma.make_fragment_A(thread_mma.partition_A(s_a));
  Tensor fragment_b0 = thread_mma.make_fragment_B(thread_mma.partition_B(s_b0));
  Tensor fragment_b1 = thread_mma.make_fragment_B(thread_mma.partition_B(s_b1));
  auto accumulator0 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto accumulator1 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto partial0 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  auto partial1 = partition_fragment_C(tiled_mma, make_shape(Int<M>{}, Int<N>{}));
  clear(accumulator0);
  clear(accumulator1);

  using RawLoad = MP31_TME_LOAD_3D<
      TME::SmemSwizzleGranularity::NONE, TME::SmemSwizzleStride::B256,
      TME::SmemSwizzleLine::B256, TME::CacheHint::CACHE_NORMAL,
      TME::CacheHint::CACHE_NONE, PrefetchSize::NONE>;

  for (int block = 0; block < blocks; ++block) {
    const int k_offset = block * K_ATOM;
    if (block == 0 && threadIdx.x < 32) {
      raw_pipeline.producer_acquire(raw_write);
      const auto barrier = raw_pipeline.producer_get_barrier_id(raw_write);
      RawLoad::copy(&packed_w_desc, barrier, raw_w,
                    k_offset / 2, tile_n, expert, K_ATOM / 2, 2 * N, 1);
      RawLoad::copy(&weight_scales_desc, barrier, smem_scale_b0,
                    tile_n * sizeof(float), block, expert, 256, 1, 1);
      RawLoad::copy(&weight_scales_desc, barrier, smem_scale_b1,
                    (tile_n + N) * sizeof(float), block, expert, 256, 1, 1);
      ++raw_write;
    }

    if (threadIdx.x < 32) {
      const int row = threadIdx.x / 2;
      const int half = threadIdx.x % 2;
      auto* destination = &s_a(row, 16 * half).storage;
      if (row < valid_rows) {
        const uint8_t* source = a_q +
            (input_row_base + row) * k_total + k_offset + 16 * half;
        MP31_LDGSTS<mute::uint128_t>::copy(
            *reinterpret_cast<const mute::uint128_t*>(source),
            *reinterpret_cast<mute::uint128_t*>(destination));
      } else {
        for (int byte = 0; byte < 16; ++byte) destination[byte] = 0;
      }
    }
    if (threadIdx.x < 16) {
      if (threadIdx.x < valid_rows) {
        MP31_LDGSTS<float>::copy(
            a_scale[(input_row_base + threadIdx.x) * blocks + block],
            smem_scale_a[threadIdx.x]);
      } else {
        smem_scale_a[threadIdx.x] = 0.0f;
      }
    }

    raw_pipeline.consumer_wait(raw_read);
    for (int group = 0; group < 2; ++group) {
      const int tid = threadIdx.x;
      const int row = (tid >> 2) + 32 * group;
      const int lane = (8 * tid) & 31;
      const int source_offset = (4 * tid + 512 * group) & 1023;
      const uint32_t packed0 = *reinterpret_cast<const uint32_t*>(
          raw_w + source_offset);
      const uint32_t packed1 = *reinterpret_cast<const uint32_t*>(
          raw_w + 1024 + source_offset);
      uint32_t lo_word0, hi_word0, lo_word1, hi_word1;
      decode_raw_u32_words(pair_lut256, packed0, lo_word0, hi_word0);
      decode_raw_u32_words(pair_lut256, packed1, lo_word1, hi_word1);
      *reinterpret_cast<uint32_t*>(&s_b0(row, lane).storage) = lo_word0;
      *reinterpret_cast<uint32_t*>(&s_b1(row, lane).storage) = lo_word1;
      *reinterpret_cast<uint32_t*>(&s_b0(row, (lane + 4) & 31).storage) = hi_word0;
      *reinterpret_cast<uint32_t*>(&s_b1(row, (lane + 4) & 31).storage) = hi_word1;
    }
    if (threadIdx.x < 32) {
      mute::ldgsts_wait();
      __syncwarp();
    }
    __syncthreads();

    clear(partial0);
    clear(partial1);
    gemm(tiled_mma, fragment_a, fragment_b0, partial0);
    gemm(tiled_mma, fragment_a, fragment_b1, partial1);
    mate::warpsquad_commit_batch();
    mate::warpsquad_wait();

    Tensor scale_a = make_tensor(
        make_smem_ptr(smem_scale_a), make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<1>{}, Int<0>{}));
    Tensor scale_b0 = make_tensor(
        make_smem_ptr(smem_scale_b0), make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<0>{}, Int<1>{}));
    Tensor scale_b1 = make_tensor(
        make_smem_ptr(smem_scale_b1), make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<0>{}, Int<1>{}));
    Tensor fragment_scale_a = thread_mma.partition_C(scale_a);
    Tensor fragment_scale_b0 = thread_mma.partition_C(scale_b0);
    Tensor fragment_scale_b1 = thread_mma.partition_C(scale_b1);
    MUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < size(accumulator0); ++index) {
      accumulator0(index) += partial0(index) * fragment_scale_a(index) *
                             fragment_scale_b0(index);
    }
    MUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < size(accumulator1); ++index) {
      accumulator1(index) += partial1(index) * fragment_scale_a(index) *
                             fragment_scale_b1(index);
    }
    raw_pipeline.consumer_release(raw_read);
    ++raw_read;
    if (block + 1 < blocks && threadIdx.x < 32) {
      const int next = block + 1;
      raw_pipeline.producer_acquire(raw_write);
      const auto barrier = raw_pipeline.producer_get_barrier_id(raw_write);
      RawLoad::copy(&packed_w_desc, barrier, raw_w,
                    (next * K_ATOM) / 2, tile_n, expert,
                    K_ATOM / 2, 2 * N, 1);
      RawLoad::copy(&weight_scales_desc, barrier, smem_scale_b0,
                    tile_n * sizeof(float), next, expert, 256, 1, 1);
      RawLoad::copy(&weight_scales_desc, barrier, smem_scale_b1,
                    (tile_n + N) * sizeof(float), next, expert, 256, 1, 1);
      ++raw_write;
    }
    __syncthreads();
  }

  Tensor staged0 = make_tensor(make_smem_ptr(smem_output0),
      make_shape(Int<M>{}, Int<N>{}), GenRowMajor{});
  Tensor staged1 = make_tensor(make_smem_ptr(smem_output1),
      make_shape(Int<M>{}, Int<N>{}), GenRowMajor{});
  copy(accumulator0, thread_mma.partition_C(staged0));
  copy(accumulator1, thread_mma.partition_C(staged1));
  __syncthreads();

  constexpr int kGroupsPerRow = (2 * N) / 32;
  const int groups = n_total / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (int group_index = warp; group_index < valid_rows * kGroupsPerRow;
       group_index += 4) {
    const int row = group_index / kGroupsPerRow;
    const int group_in_tile = group_index - row * kGroupsPerRow;
    const bool second_half = group_in_tile >= 2;
    const int group_in_half = group_in_tile & 1;
    const int column = group_in_half * 32 + lane;
    const float raw = second_half
        ? smem_output1[row * N + column]
        : smem_output0[row * N + column];
    warp_values[warp][lane] = ergo_musa::ergo_relu2_bf16(raw);
    __syncwarp();
    if (lane == 0) {
      float absmax = ergo_musa::kErgoAmaxFloor;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        absmax = fmaxf(absmax, fabsf(warp_values[warp][i]));
      }
      const float scale = absmax * (1.0f / ergo_musa::kErgoFp8Max);
      warp_scale[warp] = scale;
      relu2_scales[(output_row_base + row) * groups + tile_n / 32 +
                   group_in_tile] = scale;
    }
    __syncwarp();
    relu2_q[(output_row_base + row) * n_total + tile_n + group_in_tile * 32 +
            lane] = __musa_cvt_float_to_fp8(
        warp_values[warp][lane] * (1.0f / warp_scale[warp]),
        __MT_SATFINITE, __MT_E4M3);
  }
  (void)experts;
}

inline void launch_w4a8_grouped_m16_dual_n64_tme_w13(
    const WeightDescriptor& packed_w_desc,
    const WeightDescriptor& weight_scales_desc, const uint8_t* a_q,
    const float* a_scale, uint8_t* relu2_q, float* relu2_scales,
    const int* expert_rows, const int* input_row_offsets,
    const int* output_row_offsets, const Task* tasks, int task_count,
    int experts, int n_total, int k_total, musaStream_t stream = 0) {
  if (n_total <= 0 || n_total % 128 != 0 || k_total <= 0 || k_total % 32 != 0 ||
      experts <= 0 || task_count < 0 || a_q == nullptr || a_scale == nullptr ||
      relu2_q == nullptr || relu2_scales == nullptr ||
      (reinterpret_cast<uintptr_t>(a_q) & 15ULL) != 0 ||
      packed_w_desc.n_total != n_total ||
      packed_w_desc.k_total != k_total || packed_w_desc.experts != experts ||
      weight_scales_desc.n_total != n_total ||
      weight_scales_desc.k_total != k_total ||
      weight_scales_desc.experts != experts) {
    throw std::invalid_argument("W13 TME descriptor/launch mismatch");
  }
  if (task_count > 0) {
    w4a8_grouped_m16_dual_n64_tme_w13_kernel
        <<<task_count, 128, 0, stream>>>(
            packed_w_desc.value, weight_scales_desc.value, a_q, a_scale,
            relu2_q, relu2_scales, expert_rows, input_row_offsets,
            output_row_offsets, tasks, experts, n_total, k_total);
  }
}

}  // namespace k32::m16_dual_n64_tme_w13