#pragma once

// Isolated W2 activation-input LDGSTS candidate, derived from literal shared W2.
// Only ordinary A2q and A2 FP32 scale supply changes. A2q uses one 16B copy per
// warp0 lane with an s_a-projected canonical destination and explicit tail zero;
// A2 scale uses one FP32 copy per valid lane. Packed-W and W-scale TME remain a
// 2048B+512B transaction. All math, task order, barriers and lifetime are intact.
#include "tme_weight_descriptor.hpp"
#include "w4a8_grouped_contiguous.cuh"

#include <mutlass/pipeline/mp31_pipeline.hpp>
#include <mute/arch/copy_mp31.hpp>
#include <mute/arch/copy_mp31_tme.hpp>

namespace k32::m16_dual_n64_tme {

using Element = k32::grouped_contiguous::Element;
using Task = k32::grouped_contiguous::Task;
using k32::tme_raw::WeightDescriptor;
using namespace mute;

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "W2 u32 raw-pair preservation requires little-endian storage"
#endif

__device__ __forceinline__ void decode_w2_scale_tme_raw_u32_words(
    const uint16_t* pair_lut256, uint32_t raw,
    uint32_t& lo_word, uint32_t& hi_word) {
  const uint16_t lo = static_cast<uint16_t>(raw & 0xffffu);
  const uint16_t hi = static_cast<uint16_t>(raw >> 16);
  lo_word = static_cast<uint32_t>(pair_lut256[lo & 0xff]) |
      (static_cast<uint32_t>(pair_lut256[lo >> 8]) << 16);
  hi_word = static_cast<uint32_t>(pair_lut256[hi & 0xff]) |
      (static_cast<uint32_t>(pair_lut256[hi >> 8]) << 16);
}

template <bool kNegativeRawPair = false, bool kNegativeCanonicalOffset = false,
          bool kNegativeScaleKBlock = false, bool kNegativeScaleN = false,
          bool kNegativeScaleDestination = false, bool kNegativeAqKBlock = false,
          bool kNegativeActivationScaleKBlock = false, bool kDumpCanonicalInputs = false>
__global__ __launch_bounds__(128) void w4a8_grouped_m16_dual_n64_tme_kernel(
    MUtensorDescriptor packed_w_desc, MUtensorDescriptor weight_scales_desc,
    const uint8_t* a_q,
    const float* a_scale, const float* w_scale, float* output,
    const int* expert_rows, const int* input_row_offsets,
    const int* output_row_offsets, const Task* tasks, int experts,
    int n_total, int k_total, uint8_t* debug_a_q_images,
    float* debug_a_scale_images) {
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
  __shared__ uint8_t __attribute__((aligned(256))) raw_w[RAW_BYTES];
  __shared__ uint8_t __attribute__((aligned(16))) e2m1_lut[16];
  __shared__ uint16_t __attribute__((aligned(16))) pair_lut256[256];

  // Exact original 16 E2M1-code -> E4M3-bit mapping. pair_lut256[byte]
  // is low-nibble E4M3 in the low byte and high-nibble E4M3 in the high byte.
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
                "same raw barrier must account for packed W plus B0/B1 W scales");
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
  const int valid_rows = min(M, expert_rows[expert] - tile_m);
  const int input_row_base = input_row_offsets[expert] + tile_m;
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
      const int scale_block = kNegativeScaleKBlock ? (block + 1) % blocks : block;
      // Wrong-N uses two legal asymmetric origins: B0+1 FP32 and B1-1 FP32.
      // A uniform whole-tile N move is not a valid negative for the benchmark's
      // repeating scale constructor; these origins change actual FP32 values.
      const int scale_tile_n0 = kNegativeScaleN ? tile_n + 4 : tile_n;
      const int scale_tile_n1 = kNegativeScaleN ? tile_n + N - 4 : tile_n + N;
      // Wrong-destination sends both 256B copies to separate legal output
      // scratch arrays. The real scale arrays retain stale values until MMA.
      float* scale_destination0 = kNegativeScaleDestination ? smem_output0 : smem_scale_b0;
      float* scale_destination1 = kNegativeScaleDestination ? smem_output1 : smem_scale_b1;
      RawLoad::copy(&weight_scales_desc, barrier, scale_destination0,
                    scale_tile_n0 * sizeof(float), scale_block, expert, 256, 1, 1);
      RawLoad::copy(&weight_scales_desc, barrier, scale_destination1,
                    scale_tile_n1 * sizeof(float), scale_block, expert, 256, 1, 1);
      ++raw_write;
    }

    // Warp0's 32 lanes issue exactly one actual 16B chunk each.  The
    // destination is projected through s_a: this is NOT a linear-Smemcpy.
    if (threadIdx.x < 32) {
      const int row = threadIdx.x / 2;
      const int half = threadIdx.x % 2;
      auto* destination = &s_a(row, 16 * half).storage;
      if (row < valid_rows) {
        const int source_block = kNegativeAqKBlock ? (block + 1) % blocks : block;
        const uint8_t* source = a_q +
            (input_row_base + row) * k_total + source_block * K_ATOM + 16 * half;
        MP31_LDGSTS<mute::uint128_t>::copy(
            *reinterpret_cast<const mute::uint128_t*>(source),
            *reinterpret_cast<mute::uint128_t*>(destination));
      } else {
        for (int byte = 0; byte < 16; ++byte) destination[byte] = 0;
      }
    }
    if (threadIdx.x < 16) {
      const int source_block = kNegativeActivationScaleKBlock
          ? (block + 1) % blocks : block;
      if (threadIdx.x < valid_rows) {
        MP31_LDGSTS<float>::copy(
            a_scale[(input_row_base + threadIdx.x) * blocks + source_block],
            smem_scale_a[threadIdx.x]);
      } else {
        smem_scale_a[threadIdx.x] = 0.0f;
      }
    }
    raw_pipeline.consumer_wait(raw_read);
    static_assert(RAW_BYTES == 2048, "frozen W2 raw stage is exactly 2048B");
    static_assert(2 * sizeof(uint16_t) == sizeof(uint32_t),
                  "one u32 preserves two adjacent original raw u16 groups");
    // For original frozen-W2 raw-u16 slot q=0..511:
    //   old byte indices = 2*q and 2*q+1;
    //   row = q/8; lane = 4*(q%8).
    // One candidate u32 covers q and q+1. With group g=0,1 and h=0,1:
    //   q = 2*tid + 256*g + h;
    //   source byte = 4*tid + 512*g (+1024 for B1);
    //   row = tid/4 + 32*g; lane = (8*tid + 4*h) & 31.
    // These are adjacent old source thread positions, not iterations of one
    // old thread. B0/B1 canonical addresses remain independently projected by
    // their own s_b0/s_b1 layouts; no cross-array vector-store assumption.
    constexpr int RAW_MAX_BYTE_INCLUSIVE = 4 * 127 + 512 * 1 + 1024 + 3;
    static_assert(RAW_MAX_BYTE_INCLUSIVE == 2047,
                  "positive W2 u32 access is bounded by the frozen raw stage");
    for (int group = 0; group < 2; ++group) {
      const int tid = threadIdx.x;
      const int row = (tid >> 2) + 32 * group;
      const int lane = (8 * tid) & 31;
      const int source_offset = (4 * tid + 512 * group +
          (kNegativeRawPair ? 16 : 0)) & 1023;
      const uint32_t packed0 = *reinterpret_cast<const uint32_t*>(
          raw_w + source_offset);
      const uint32_t packed1 = *reinterpret_cast<const uint32_t*>(
          raw_w + 1024 + source_offset);
      uint32_t lo_word0, hi_word0, lo_word1, hi_word1;
      decode_w2_scale_tme_raw_u32_words(pair_lut256, packed0, lo_word0, hi_word0);
      decode_w2_scale_tme_raw_u32_words(pair_lut256, packed1, lo_word1, hi_word1);
      const int lo_row = kNegativeCanonicalOffset ? ((row + 1) & (N - 1)) : row;
      const int hi_row = lo_row;
      *reinterpret_cast<uint32_t*>(&s_b0(lo_row, lane).storage) = lo_word0;
      *reinterpret_cast<uint32_t*>(&s_b1(lo_row, lane).storage) = lo_word1;
      *reinterpret_cast<uint32_t*>(&s_b0(hi_row, (lane + 4) & 31).storage) = hi_word0;
      *reinterpret_cast<uint32_t*>(&s_b1(hi_row, (lane + 4) & 31).storage) = hi_word1;
    }
    // Every warp still reaches the original post-decode CTA publication. Only
    // warp0 drains its per-thread LDGSTS (including lanes with no valid Aq
    // copy); the wait does not account for or replace the TME raw transaction.
    if (threadIdx.x < 32) {
      mute::ldgsts_wait();
      __syncwarp();
    }
    __syncthreads();
    if constexpr (kDumpCanonicalInputs) {
      // Read each logical canonical coordinate through the actual s_a layout.
      // A fixed 4096-base offset table must not be reused as a universal oracle
      // for this W2 kernel's arbitrary SMEM base. Production compiles this out.
      for (int index = threadIdx.x; index < M * K_ATOM; index += blockDim.x) {
        const int row = index / K_ATOM;
        const int lane = index % K_ATOM;
        debug_a_q_images[(static_cast<size_t>(blockIdx.x) * blocks + block) *
                         (M * K_ATOM) + index] = s_a(row, lane).storage;
      }
      for (int index = threadIdx.x; index < M; index += blockDim.x) {
        debug_a_scale_images[(static_cast<size_t>(blockIdx.x) * blocks + block) * M + index] =
            smem_scale_a[index];
      }
    }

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
    // Single mechanical change: issue the identical packed-W and W-scale TME
    // transaction for K+1 after raw release, before the unchanged tail barrier.
    // A2q/A2scale are ordinary LDGSTS and are not part of this transaction.
    if (block + 1 < blocks) {
      if (threadIdx.x < 32) {
        const int next = block + 1;
        raw_pipeline.producer_acquire(raw_write);
        const auto barrier = raw_pipeline.producer_get_barrier_id(raw_write);
        RawLoad::copy(&packed_w_desc, barrier, raw_w,
                      (next * K_ATOM) / 2, tile_n, expert, K_ATOM / 2, 2 * N, 1);
        const int scale_block = kNegativeScaleKBlock ? (next + 1) % blocks : next;
        // Wrong-N uses two legal asymmetric origins: B0+1 FP32 and B1-1 FP32.
        // A uniform whole-tile N move is not a valid negative for the benchmark's
        // repeating scale constructor; these origins change actual FP32 values.
        const int scale_tile_n0 = kNegativeScaleN ? tile_n + 4 : tile_n;
        const int scale_tile_n1 = kNegativeScaleN ? tile_n + N - 4 : tile_n + N;
        // Wrong-destination sends both 256B copies to separate legal output
        // scratch arrays. The real scale arrays retain stale values until MMA.
        float* scale_destination0 = kNegativeScaleDestination ? smem_output0 : smem_scale_b0;
        float* scale_destination1 = kNegativeScaleDestination ? smem_output1 : smem_scale_b1;
        RawLoad::copy(&weight_scales_desc, barrier, scale_destination0,
                      scale_tile_n0 * sizeof(float), scale_block, expert, 256, 1, 1);
        RawLoad::copy(&weight_scales_desc, barrier, scale_destination1,
                      scale_tile_n1 * sizeof(float), scale_block, expert, 256, 1, 1);
        ++raw_write;
      }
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
  const int output_row_base = output_row_offsets[expert] + tile_m;
  for (int index = threadIdx.x; index < valid_rows * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index % N;
    const int output_index = (output_row_base + row) * n_total + tile_n + column;
    output[output_index] = smem_output0[index];
    output[output_index + N] = smem_output1[index];
  }
  (void)experts;
  (void)w_scale;
}

template <bool kNegativeRawPair = false, bool kNegativeCanonicalOffset = false,
          bool kNegativeScaleKBlock = false, bool kNegativeScaleN = false,
          bool kNegativeScaleDestination = false, bool kNegativeAqKBlock = false,
          bool kNegativeActivationScaleKBlock = false, bool kDumpCanonicalInputs = false>
inline void launch_w4a8_grouped_m16_dual_n64_tme(
    const WeightDescriptor& packed_w_desc,
    const WeightDescriptor& weight_scales_desc, const uint8_t* a_q,
    const float* a_scale, const float* w_scale, float* output,
    const int* expert_rows, const int* input_row_offsets,
    const int* output_row_offsets, const Task* tasks, int task_count,
    int experts, int n_total, int k_total,
    uint8_t* debug_a_q_images = nullptr,
    float* debug_a_scale_images = nullptr, musaStream_t stream = 0) {
  if (n_total <= 0 || n_total % 128 != 0 || k_total <= 0 || k_total % 32 != 0 ||
      experts <= 0 || task_count < 0 || a_q == nullptr || a_scale == nullptr ||
      output == nullptr || (reinterpret_cast<uintptr_t>(a_q) & 15ULL) != 0 ||
      (kDumpCanonicalInputs && (debug_a_q_images == nullptr || debug_a_scale_images == nullptr)) ||
      packed_w_desc.n_total != n_total ||
      packed_w_desc.k_total != k_total || packed_w_desc.experts != experts ||
      weight_scales_desc.n_total != n_total ||
      weight_scales_desc.k_total != k_total ||
      weight_scales_desc.experts != experts) {
    throw std::invalid_argument("W2 pair-u32 descriptor/launch mismatch");
  }
  if (task_count > 0) {
    static_assert(sizeof(mute::uint128_t) == 16,
                  "A2q uses one 16B copy per lane, never an aggregate linearSMEM copy");
    w4a8_grouped_m16_dual_n64_tme_kernel<kNegativeRawPair, kNegativeCanonicalOffset,
        kNegativeScaleKBlock, kNegativeScaleN, kNegativeScaleDestination,
        kNegativeAqKBlock, kNegativeActivationScaleKBlock, kDumpCanonicalInputs>
        <<<task_count, 128, 0, stream>>>(packed_w_desc.value, weight_scales_desc.value,
            a_q, a_scale, w_scale, output,
            expert_rows, input_row_offsets, output_row_offsets, tasks, experts,
            n_total, k_total, debug_a_q_images, debug_a_scale_images);
  }
}

}  // namespace k32::m16_dual_n64_tme
