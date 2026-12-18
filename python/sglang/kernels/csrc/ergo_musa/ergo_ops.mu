#include <torch/library.h>
#include <torch/extension.h>
#include <ATen/ATen.h>

#include <mutex>
#include <unordered_map>
#include <musa_runtime.h>

#include "torch_musa/csrc/core/MUSAStream.h"

#include "relu2_mxfp8_k32.cuh"
#include "quant_mxfp8_k32.cuh"
#include "layout_ops.cuh"
#include "packed_compact.cuh"
#include "route_rmsnorm_weighted_sum.cuh"
#include "w4a8_grouped_m16_n64.cuh"
#include "w4a8_grouped_m16_dual_n64_tme.cuh"
#include "w4a8_grouped_m16_dual_n64_tme_w13.cuh"
#include "w4a8_grouped_m16_n64_ksplit.cuh"
#include "w4a8_grouped_m16_n64_ksplit_direct.cuh"
#include "w4a8_grouped_m32_n64_ksplit_direct.cuh"
#include "w4a8_grouped_m16_pair_m.cuh"
#include "router_gemm.cuh"
#include "elementwise_ops.cuh"

namespace {

void check_musa(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_musa(), name, " must be a MUSA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void quant_mxfp8(
    const at::Tensor& input,
    at::Tensor q,
    at::Tensor scales,
    int64_t rows,
    int64_t width) {
  check_musa(input, "input");
  check_musa(q, "q");
  check_musa(scales, "scales");
  TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(width % 32 == 0, "width must be divisible by 32");
  TORCH_CHECK(input.numel() == rows * width, "input shape mismatch");
  TORCH_CHECK(q.numel() == rows * width, "q shape mismatch");
  TORCH_CHECK(scales.numel() == rows * (width / 32),
              "scales shape mismatch");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::quant_mxfp8(
      input.data_ptr<float>(), q.data_ptr<uint8_t>(),
      scales.data_ptr<float>(), static_cast<int>(rows),
      static_cast<int>(width), stream);
}

void relu2_mxfp8(
    const at::Tensor& up,
    at::Tensor activated,
    at::Tensor q,
    at::Tensor scales,
    int64_t rows,
    int64_t intermediate) {
  check_musa(up, "up");
  check_musa(activated, "activated");
  check_musa(q, "q");
  check_musa(scales, "scales");
  TORCH_CHECK(up.scalar_type() == at::kFloat, "up must be float32");
  TORCH_CHECK(activated.scalar_type() == at::kFloat, "activated must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(intermediate % ergo_musa::kActivationGroup == 0,
              "intermediate must be divisible by 32");
  TORCH_CHECK(up.numel() == rows * intermediate, "up shape mismatch");
  TORCH_CHECK(activated.numel() == rows * intermediate,
              "activated shape mismatch");
  TORCH_CHECK(q.numel() == rows * intermediate, "q shape mismatch");
  TORCH_CHECK(scales.numel() == rows * (intermediate / 32),
              "scales shape mismatch");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::relu2_mxfp8_k32(
      up.data_ptr<float>(), activated.data_ptr<float>(),
      q.data_ptr<uint8_t>(), scales.data_ptr<float>(),
      static_cast<int>(rows), static_cast<int>(intermediate), stream);
}

void quant_mxfp8_dynamic(
    const at::Tensor& input,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& total_rows,
    int64_t max_rows,
    int64_t width) {
  check_musa(input, "input");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(total_rows, "total_rows");
  TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(total_rows.scalar_type() == at::kInt,
              "total_rows must be int32");
  TORCH_CHECK(width % 32 == 0, "width must be divisible by 32");
  TORCH_CHECK(input.numel() == max_rows * width, "input shape mismatch");
  TORCH_CHECK(q.numel() == max_rows * width, "q shape mismatch");
  TORCH_CHECK(scales.numel() == max_rows * (width / 32),
              "scales shape mismatch");
  TORCH_CHECK(total_rows.numel() == 1, "total_rows must have one element");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::quant_mxfp8(
      input.data_ptr<float>(), q.data_ptr<uint8_t>(),
      scales.data_ptr<float>(), static_cast<int>(max_rows),
      static_cast<int>(width), stream, total_rows.data_ptr<int32_t>());
}

void quant_mxfp8_dynamic_bf16(
    const at::Tensor& input,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& total_rows,
    int64_t max_rows,
    int64_t width) {
  check_musa(input, "input");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(total_rows, "total_rows");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bf16");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(total_rows.scalar_type() == at::kInt,
              "total_rows must be int32");
  TORCH_CHECK(width % 32 == 0, "width must be divisible by 32");
  TORCH_CHECK(input.numel() == max_rows * width, "input shape mismatch");
  TORCH_CHECK(q.numel() == max_rows * width, "q shape mismatch");
  TORCH_CHECK(scales.numel() == max_rows * (width / 32),
              "scales shape mismatch");
  TORCH_CHECK(total_rows.numel() == 1, "total_rows must have one element");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::quant_mxfp8_bf16(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr()),
      q.data_ptr<uint8_t>(), scales.data_ptr<float>(),
      static_cast<int>(max_rows), static_cast<int>(width), stream,
      total_rows.data_ptr<int32_t>());
}

void relu2_mxfp8_dynamic(
    const at::Tensor& up,
    at::Tensor activated,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& total_rows,
    int64_t max_rows,
    int64_t intermediate) {
  check_musa(up, "up");
  check_musa(activated, "activated");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(total_rows, "total_rows");
  TORCH_CHECK(up.scalar_type() == at::kFloat, "up must be float32");
  TORCH_CHECK(activated.scalar_type() == at::kFloat,
              "activated must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(total_rows.scalar_type() == at::kInt,
              "total_rows must be int32");
  TORCH_CHECK(intermediate % 32 == 0, "intermediate must be divisible by 32");
  TORCH_CHECK(up.numel() == max_rows * intermediate, "up shape mismatch");
  TORCH_CHECK(activated.numel() == max_rows * intermediate,
              "activated shape mismatch");
  TORCH_CHECK(q.numel() == max_rows * intermediate, "q shape mismatch");
  TORCH_CHECK(scales.numel() == max_rows * (intermediate / 32),
              "scales shape mismatch");
  TORCH_CHECK(total_rows.numel() == 1, "total_rows must have one element");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::relu2_mxfp8_k32(
      up.data_ptr<float>(), activated.data_ptr<float>(),
      q.data_ptr<uint8_t>(), scales.data_ptr<float>(),
      static_cast<int>(max_rows), static_cast<int>(intermediate), stream,
      total_rows.data_ptr<int32_t>());
}

void relu2_mxfp8_dynamic_noact(
    const at::Tensor& up,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& total_rows,
    int64_t max_rows,
    int64_t intermediate) {
  check_musa(up, "up");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(total_rows, "total_rows");
  TORCH_CHECK(up.scalar_type() == at::kFloat, "up must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(total_rows.scalar_type() == at::kInt,
              "total_rows must be int32");
  TORCH_CHECK(intermediate % 32 == 0, "intermediate must be divisible by 32");
  TORCH_CHECK(up.numel() == max_rows * intermediate, "up shape mismatch");
  TORCH_CHECK(q.numel() == max_rows * intermediate, "q shape mismatch");
  TORCH_CHECK(scales.numel() == max_rows * (intermediate / 32),
              "scales shape mismatch");
  TORCH_CHECK(total_rows.numel() == 1, "total_rows must have one element");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::relu2_mxfp8_k32_noact(
      up.data_ptr<float>(), q.data_ptr<uint8_t>(), scales.data_ptr<float>(),
      static_cast<int>(max_rows), static_cast<int>(intermediate), stream,
      total_rows.data_ptr<int32_t>());
}

void quant_mxfp8_packed(
    const at::Tensor& input,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t width) {
  check_musa(input, "input");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(counts, "counts");
  TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(width % 32 == 0, "width must be divisible by 32");
  const int rows = static_cast<int>(input.size(0));
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(experts > 0 && rows == experts * max_rows_per_expert,
              "packed rows/counts shape mismatch");
  TORCH_CHECK(q.numel() == input.numel(), "q shape mismatch");
  TORCH_CHECK(scales.numel() == rows * (width / 32),
              "scales shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::quant_mxfp8(
      input.data_ptr<float>(), q.data_ptr<uint8_t>(),
      scales.data_ptr<float>(), rows, static_cast<int>(width), stream,
      nullptr, counts.data_ptr<int32_t>(),
      static_cast<int>(max_rows_per_expert));
}

void quant_mxfp8_packed_bf16(
    const at::Tensor& input,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t width) {
  check_musa(input, "input");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(counts, "counts");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bf16");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(width % 32 == 0, "width must be divisible by 32");
  const int rows = static_cast<int>(input.size(0));
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(experts > 0 && rows == experts * max_rows_per_expert,
              "packed rows/counts shape mismatch");
  TORCH_CHECK(q.numel() == input.numel(), "q shape mismatch");
  TORCH_CHECK(scales.numel() == rows * (width / 32),
              "scales shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::quant_mxfp8_bf16(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr()),
      q.data_ptr<uint8_t>(), scales.data_ptr<float>(), rows,
      static_cast<int>(width), stream, nullptr, counts.data_ptr<int32_t>(),
      static_cast<int>(max_rows_per_expert), 8);
}

void relu2_mxfp8_packed(
    const at::Tensor& up,
    at::Tensor activated,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t intermediate) {
  check_musa(up, "up");
  check_musa(activated, "activated");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(counts, "counts");
  TORCH_CHECK(up.scalar_type() == at::kFloat, "up must be float32");
  TORCH_CHECK(activated.scalar_type() == at::kFloat,
              "activated must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(intermediate % 32 == 0,
              "intermediate must be divisible by 32");
  const int rows = static_cast<int>(up.size(0));
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(experts > 0 && rows == experts * max_rows_per_expert,
              "packed rows/counts shape mismatch");
  TORCH_CHECK(activated.numel() == up.numel(), "activated shape mismatch");
  TORCH_CHECK(q.numel() == up.numel(), "q shape mismatch");
  TORCH_CHECK(scales.numel() == rows * (intermediate / 32),
              "scales shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::relu2_mxfp8_k32(
      up.data_ptr<float>(), activated.data_ptr<float>(),
      q.data_ptr<uint8_t>(), scales.data_ptr<float>(), rows,
      static_cast<int>(intermediate), stream, nullptr,
      counts.data_ptr<int32_t>(), static_cast<int>(max_rows_per_expert), 8);
}

void relu2_mxfp8_packed_noact(
    const at::Tensor& up,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t intermediate) {
  check_musa(up, "up");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(counts, "counts");
  TORCH_CHECK(up.scalar_type() == at::kFloat, "up must be float32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be float32");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(intermediate % 32 == 0,
              "intermediate must be divisible by 32");
  const int rows = static_cast<int>(up.size(0));
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(experts > 0 && rows == experts * max_rows_per_expert,
              "packed rows/counts shape mismatch");
  TORCH_CHECK(q.numel() == up.numel(), "q shape mismatch");
  TORCH_CHECK(scales.numel() == rows * (intermediate / 32),
              "scales shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::relu2_mxfp8_k32_noact(
      up.data_ptr<float>(), q.data_ptr<uint8_t>(), scales.data_ptr<float>(),
      rows, static_cast<int>(intermediate), stream, nullptr,
      counts.data_ptr<int32_t>(), static_cast<int>(max_rows_per_expert), 8);
}

void relu2_mxfp8_ksplit_packed(
    const at::Tensor& partial,
    at::Tensor q,
    at::Tensor scales,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t intermediate,
    int64_t k_split) {
  check_musa(partial, "partial");
  check_musa(q, "q");
  check_musa(scales, "scales");
  check_musa(counts, "counts");
  TORCH_CHECK(partial.scalar_type() == at::kFloat, "partial must be fp32");
  TORCH_CHECK(q.scalar_type() == at::kByte, "q must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must be fp32");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(intermediate % 32 == 0,
              "intermediate must be divisible by 32");
  TORCH_CHECK(k_split > 0, "k_split must be positive");
  const int experts = static_cast<int>(counts.numel());
  const int rows = experts * static_cast<int>(max_rows_per_expert);
  TORCH_CHECK(partial.dim() == 3 && partial.size(0) == k_split &&
                  partial.size(1) == rows && partial.size(2) == intermediate,
              "partial must be [k_split, rows, intermediate]");
  TORCH_CHECK(q.numel() == rows * intermediate, "q shape mismatch");
  TORCH_CHECK(scales.numel() == rows * (intermediate / 32),
              "scales shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::relu2_mxfp8_ksplit_packed(
      partial.data_ptr<float>(), q.data_ptr<uint8_t>(),
      scales.data_ptr<float>(), rows, static_cast<int>(intermediate),
      static_cast<int>(k_split), counts.data_ptr<int32_t>(),
      static_cast<int>(max_rows_per_expert), stream);
}

void gather_packed_compact(
    const at::Tensor& packed,
    const at::Tensor& counts,
    const at::Tensor& src_offsets,
    const at::Tensor& dst_offsets,
    at::Tensor compact,
    at::Tensor compact_ids,
    int64_t max_rows,
    int64_t hidden) {
  check_musa(packed, "packed");
  check_musa(counts, "counts");
  check_musa(src_offsets, "src_offsets");
  check_musa(dst_offsets, "dst_offsets");
  check_musa(compact, "compact");
  check_musa(compact_ids, "compact_ids");
  TORCH_CHECK(packed.scalar_type() == at::kBFloat16, "packed must be bf16");
  TORCH_CHECK(compact.scalar_type() == at::kBFloat16,
              "compact must be bf16");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(src_offsets.scalar_type() == at::kInt,
              "src_offsets must be int32");
  TORCH_CHECK(dst_offsets.scalar_type() == at::kInt,
              "dst_offsets must be int32");
  TORCH_CHECK(compact_ids.scalar_type() == at::kInt,
              "compact_ids must be int32");
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(packed.dim() == 3 && packed.size(0) == experts &&
                  packed.size(1) == max_rows && packed.size(2) == hidden,
              "packed shape mismatch");
  TORCH_CHECK(compact.dim() == 2 && compact.size(1) == hidden,
              "compact shape mismatch");
  TORCH_CHECK(compact_ids.dim() == 2 && compact_ids.size(1) == 1 &&
                  compact_ids.size(0) == compact.size(0),
              "compact_ids shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::gather_packed_compact(
      reinterpret_cast<const __mt_bfloat16*>(packed.data_ptr()),
      counts.data_ptr<int32_t>(), src_offsets.data_ptr<int32_t>(),
      dst_offsets.data_ptr<int32_t>(),
      reinterpret_cast<__mt_bfloat16*>(compact.data_ptr()),
      compact_ids.data_ptr<int32_t>(), experts,
      static_cast<int>(max_rows), static_cast<int>(hidden), stream);
}

void scatter_packed_compact(
    const at::Tensor& compact,
    const at::Tensor& counts,
    const at::Tensor& src_offsets,
    const at::Tensor& dst_offsets,
    at::Tensor packed,
    int64_t max_rows,
    int64_t hidden) {
  check_musa(compact, "compact");
  check_musa(counts, "counts");
  check_musa(src_offsets, "src_offsets");
  check_musa(dst_offsets, "dst_offsets");
  check_musa(packed, "packed");
  TORCH_CHECK(compact.scalar_type() == at::kBFloat16,
              "compact must be bf16");
  TORCH_CHECK(packed.scalar_type() == at::kBFloat16, "packed must be bf16");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(src_offsets.scalar_type() == at::kInt,
              "src_offsets must be int32");
  TORCH_CHECK(dst_offsets.scalar_type() == at::kInt,
              "dst_offsets must be int32");
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(packed.dim() == 3 && packed.size(0) == experts &&
                  packed.size(1) == max_rows && packed.size(2) == hidden,
              "packed shape mismatch");
  TORCH_CHECK(compact.dim() == 2 && compact.size(1) == hidden,
              "compact shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::scatter_packed_compact(
      reinterpret_cast<const __mt_bfloat16*>(compact.data_ptr()),
      counts.data_ptr<int32_t>(), src_offsets.data_ptr<int32_t>(),
      dst_offsets.data_ptr<int32_t>(),
      reinterpret_cast<__mt_bfloat16*>(packed.data_ptr()), experts,
      static_cast<int>(max_rows), static_cast<int>(hidden), stream);
}

void route_layout(
    const at::Tensor& topk_ids,
    int64_t num_experts,
    int64_t max_m_tiles,
    int64_t n_tiles,
    at::Tensor counts,
    at::Tensor padded,
    at::Tensor input_offsets,
    at::Tensor output_offsets,
    at::Tensor route_rows,
    at::Tensor tasks,
    at::Tensor total_padded,
    at::Tensor route_counter) {
  check_musa(topk_ids, "topk_ids");
  check_musa(counts, "counts");
  check_musa(padded, "padded");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(route_rows, "route_rows");
  check_musa(tasks, "tasks");
  check_musa(total_padded, "total_padded");
  check_musa(route_counter, "route_counter");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "topk_ids must be int32");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be [tokens, topk]");
  const int tokens = static_cast<int>(topk_ids.size(0));
  const int topk = static_cast<int>(topk_ids.size(1));
  TORCH_CHECK(counts.numel() == num_experts, "counts shape mismatch");
  TORCH_CHECK(padded.numel() == num_experts, "padded shape mismatch");
  TORCH_CHECK(input_offsets.numel() == num_experts,
              "input_offsets shape mismatch");
  TORCH_CHECK(output_offsets.numel() == num_experts,
              "output_offsets shape mismatch");
  TORCH_CHECK(route_rows.numel() == tokens * topk, "route_rows shape mismatch");
  TORCH_CHECK(tasks.numel() == num_experts * max_m_tiles * n_tiles * 3,
              "tasks shape mismatch");
  TORCH_CHECK(total_padded.numel() == 1, "total_padded shape mismatch");
  TORCH_CHECK(route_counter.numel() == num_experts,
              "route_counter shape mismatch");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::route_layout_launch(
      topk_ids.data_ptr<int32_t>(), tokens, topk,
      static_cast<int>(num_experts), static_cast<int>(max_m_tiles),
      static_cast<int>(n_tiles), counts.data_ptr<int32_t>(),
      padded.data_ptr<int32_t>(), input_offsets.data_ptr<int32_t>(),
      output_offsets.data_ptr<int32_t>(), route_rows.data_ptr<int32_t>(),
      tasks.data_ptr<int32_t>(), total_padded.data_ptr<int32_t>(),
      route_counter.data_ptr<int32_t>(), stream);
}

void build_tasks(
    const at::Tensor& counts,
    int64_t num_experts,
    int64_t max_m_tiles,
    int64_t n_tiles,
    at::Tensor tasks) {
  check_musa(counts, "counts");
  check_musa(tasks, "tasks");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(tasks.numel() == num_experts * max_m_tiles * n_tiles * 3,
              "tasks shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::build_tasks_launch(
      counts.data_ptr<int32_t>(), static_cast<int>(num_experts),
      static_cast<int>(max_m_tiles), static_cast<int>(n_tiles),
      tasks.data_ptr<int32_t>(), stream);
}

void scatter_rows(
    const at::Tensor& hidden,
    const at::Tensor& topk_ids,
    const at::Tensor& route_rows,
    const at::Tensor& output_offsets,
    at::Tensor output,
    int64_t topk,
    int64_t hidden_size) {
  check_musa(hidden, "hidden");
  check_musa(topk_ids, "topk_ids");
  check_musa(route_rows, "route_rows");
  check_musa(output_offsets, "output_offsets");
  check_musa(output, "output");
  const int tokens = static_cast<int>(topk_ids.size(0));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::scatter_rows_launch(
      hidden.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
      route_rows.data_ptr<int32_t>(), output_offsets.data_ptr<int32_t>(),
      output.data_ptr<float>(), tokens * static_cast<int>(topk),
      static_cast<int>(topk), static_cast<int>(hidden_size), stream);
}

void gather_routes(
    const at::Tensor& expert_output,
    const at::Tensor& topk_ids,
    const at::Tensor& route_rows,
    const at::Tensor& output_offsets,
    at::Tensor route_output,
    int64_t topk,
    int64_t hidden_size) {
  check_musa(expert_output, "expert_output");
  check_musa(topk_ids, "topk_ids");
  check_musa(route_rows, "route_rows");
  check_musa(output_offsets, "output_offsets");
  check_musa(route_output, "route_output");
  const int tokens = static_cast<int>(topk_ids.size(0));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::gather_routes_launch(
      expert_output.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
      route_rows.data_ptr<int32_t>(), output_offsets.data_ptr<int32_t>(),
      route_output.data_ptr<float>(), tokens * static_cast<int>(topk),
      static_cast<int>(topk), static_cast<int>(hidden_size), stream);
}

void route_rmsnorm_weighted_sum(
    const at::Tensor& expert_out,
    const at::Tensor& expert_ids,
    const at::Tensor& route_weights,
    const at::Tensor& norm_scales,
    at::Tensor normalized_scratch,
    at::Tensor output,
    int64_t topk,
    int64_t hidden,
    int64_t num_experts,
    double eps) {
  check_musa(expert_out, "expert_out");
  check_musa(expert_ids, "expert_ids");
  check_musa(route_weights, "route_weights");
  check_musa(norm_scales, "norm_scales");
  check_musa(normalized_scratch, "normalized_scratch");
  check_musa(output, "output");
  TORCH_CHECK(expert_out.scalar_type() == at::kFloat, "expert_out must be float32");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt, "expert_ids must be int32");
  TORCH_CHECK(route_weights.scalar_type() == at::kFloat,
              "route_weights must be float32");
  TORCH_CHECK(norm_scales.scalar_type() == at::kFloat,
              "norm_scales must be float32");
  TORCH_CHECK(normalized_scratch.scalar_type() == at::kFloat,
              "normalized_scratch must be float32");
  TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be float32");
  TORCH_CHECK(hidden == 8192, "route finalizer currently requires hidden=8192");
  TORCH_CHECK(topk > 0 && topk <= 256, "topk out of range");
  TORCH_CHECK(expert_out.dim() == 3, "expert_out must be [tokens, topk, hidden]");
  const int64_t tokens = expert_out.size(0);
  TORCH_CHECK(expert_out.size(1) == topk && expert_out.size(2) == hidden,
              "expert_out shape mismatch");
  TORCH_CHECK(expert_ids.numel() == tokens * topk, "expert_ids shape mismatch");
  TORCH_CHECK(route_weights.numel() == tokens * topk,
              "route_weights shape mismatch");
  TORCH_CHECK(norm_scales.size(0) == num_experts &&
                  norm_scales.size(1) == hidden,
              "norm_scales shape mismatch");
  TORCH_CHECK(normalized_scratch.numel() >= tokens * topk * hidden,
              "normalized scratch too small");
  TORCH_CHECK(output.numel() == tokens * hidden, "output shape mismatch");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::route_rmsnorm_normalize_kernel
      <<<tokens * topk, ergo_musa::kRouteThreads, 0, stream>>>(
          expert_out.data_ptr<float>(), expert_ids.data_ptr<int32_t>(),
          norm_scales.data_ptr<float>(), normalized_scratch.data_ptr<float>(),
          static_cast<int>(tokens * topk), static_cast<int>(hidden),
          static_cast<int>(num_experts), static_cast<float>(eps));
  ergo_musa::route_weighted_sum_t_kernel<ergo_musa::kRouteSumThreads>
      <<<tokens, ergo_musa::kRouteSumThreads, 0, stream>>>(
          normalized_scratch.data_ptr<float>(), route_weights.data_ptr<float>(),
          output.data_ptr<float>(), static_cast<int>(tokens),
          static_cast<int>(topk), static_cast<int>(hidden));
}

void w4a8_grouped_m16_n64(
    const at::Tensor& a_q,
    const at::Tensor& a_scale,
    const at::Tensor& packed_w,
    const at::Tensor& w_scale,
    const at::Tensor& expert_rows,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    const at::Tensor& tasks,
    at::Tensor output,
    int64_t n,
    int64_t k) {
  check_musa(a_q, "a_q");
  check_musa(a_scale, "a_scale");
  check_musa(packed_w, "packed_w");
  check_musa(w_scale, "w_scale");
  check_musa(expert_rows, "expert_rows");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(tasks, "tasks");
  check_musa(output, "output");
  TORCH_CHECK(a_q.scalar_type() == at::kByte, "a_q must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat, "a_scale must be float32");
  TORCH_CHECK(packed_w.scalar_type() == at::kByte, "packed_w must be uint8");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be float32");
  TORCH_CHECK(expert_rows.scalar_type() == at::kInt, "expert_rows must be int32");
  TORCH_CHECK(input_offsets.scalar_type() == at::kInt,
              "input_offsets must be int32");
  TORCH_CHECK(output_offsets.scalar_type() == at::kInt,
              "output_offsets must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be float32");
  TORCH_CHECK(n % 64 == 0 && k % 32 == 0, "N must be 64-aligned, K 32-aligned");
  TORCH_CHECK(packed_w.dim() == 3 && packed_w.size(1) == n &&
                  packed_w.size(2) == k / 2,
              "packed_w must be [experts, N, K/2]");
  TORCH_CHECK(w_scale.dim() == 3 && w_scale.size(1) == k / 32 &&
                  w_scale.size(2) == n,
              "w_scale must be [experts, K/32, N]");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 3,
              "tasks must be [num_tasks, 3]");
  TORCH_CHECK(a_q.size(1) == k && a_scale.size(1) == k / 32,
              "activation shape mismatch");

  const int experts = static_cast<int>(packed_w.size(0));
  const int num_tasks = static_cast<int>(tasks.size(0));
  if (num_tasks == 0) return;
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  k32::m16_n64::w4a8_grouped_m16_n64_kernel<<<num_tasks, 128, 0, stream>>>(
      a_q.data_ptr<uint8_t>(), packed_w.data_ptr<uint8_t>(),
      a_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
      output.data_ptr<float>(), expert_rows.data_ptr<int32_t>(),
      input_offsets.data_ptr<int32_t>(), output_offsets.data_ptr<int32_t>(),
      reinterpret_cast<const k32::grouped_contiguous::Task*>(
          tasks.data_ptr<int32_t>()),
      experts, static_cast<int>(n), static_cast<int>(k));
}

k32::tme_raw::WeightDescriptor make_w4a8_scale_descriptor(
    const float* w_scale, int experts, int n_total, int k_total) {
  k32::tme_raw::WeightDescriptor result;
  result.n_total = n_total;
  result.k_total = k_total;
  result.experts = experts;
  const int k_blocks = k_total / 32;
  const std::array<muuint64_t, 3> dims = {
      static_cast<muuint64_t>(n_total) * sizeof(float),
      static_cast<muuint64_t>(k_blocks),
      static_cast<muuint64_t>(experts)};
  const std::array<muuint64_t, 2> strides = {
      static_cast<muuint64_t>(n_total) * sizeof(float),
      static_cast<muuint64_t>(n_total) * k_blocks * sizeof(float)};
  k32::tme_raw::check_driver(
      muTensorDescriptorEncode(
          &result.value, MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
          static_cast<muuint32_t>(dims.size()),
          const_cast<float*>(w_scale), dims.data(), strides.data(),
          MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE, 0),
      "muTensorDescriptorEncode W scale[E,K/32,N]");
  return result;
}

struct W4a8TmeDescKey {
  const void* weight;
  const void* scale;
  int experts;
  int n;
  int k;
  bool operator==(const W4a8TmeDescKey& other) const {
    return weight == other.weight && scale == other.scale &&
           experts == other.experts && n == other.n && k == other.k;
  }
};

struct W4a8TmeDescKeyHash {
  size_t operator()(const W4a8TmeDescKey& key) const {
    size_t h = std::hash<const void*>()(key.weight);
    h ^= std::hash<const void*>()(key.scale) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>()(key.experts) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>()(key.n) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>()(key.k) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

std::pair<k32::tme_raw::WeightDescriptor, k32::tme_raw::WeightDescriptor>
get_w4a8_tme_descriptors(
    const uint8_t* packed_w, const float* w_scale,
    int experts, int n, int k) {
  static std::mutex mutex;
  static std::unordered_map<
      W4a8TmeDescKey,
      std::pair<k32::tme_raw::WeightDescriptor, k32::tme_raw::WeightDescriptor>,
      W4a8TmeDescKeyHash>
      cache;
  const W4a8TmeDescKey key{packed_w, w_scale, experts, n, k};
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(key);
  if (it == cache.end()) {
    auto weight = k32::tme_raw::make_weight_descriptor(
        packed_w, experts, n, k);
    auto scale = make_w4a8_scale_descriptor(w_scale, experts, n, k);
    it = cache.emplace(key, std::make_pair(weight, scale)).first;
  }
  return it->second;
}

void w4a8_grouped_m16_dual_n64_tme(
    const at::Tensor& a_q,
    const at::Tensor& a_scale,
    const at::Tensor& packed_w,
    const at::Tensor& w_scale,
    const at::Tensor& expert_rows,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    const at::Tensor& tasks,
    at::Tensor output,
    int64_t n,
    int64_t k) {
  check_musa(a_q, "a_q");
  check_musa(a_scale, "a_scale");
  check_musa(packed_w, "packed_w");
  check_musa(w_scale, "w_scale");
  check_musa(expert_rows, "expert_rows");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(tasks, "tasks");
  check_musa(output, "output");
  TORCH_CHECK(a_q.scalar_type() == at::kByte, "a_q must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat, "a_scale must be float32");
  TORCH_CHECK(packed_w.scalar_type() == at::kByte, "packed_w must be uint8");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be float32");
  TORCH_CHECK(expert_rows.scalar_type() == at::kInt, "expert_rows must be int32");
  TORCH_CHECK(input_offsets.scalar_type() == at::kInt,
              "input_offsets must be int32");
  TORCH_CHECK(output_offsets.scalar_type() == at::kInt,
              "output_offsets must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be float32");
  TORCH_CHECK(n % 128 == 0 && k % 32 == 0, "N must be 128-aligned, K 32-aligned");
  TORCH_CHECK(packed_w.dim() == 3 && packed_w.size(1) == n &&
                  packed_w.size(2) == k / 2,
              "packed_w must be [experts, N, K/2]");
  TORCH_CHECK(w_scale.dim() == 3 && w_scale.size(1) == k / 32 &&
                  w_scale.size(2) == n,
              "w_scale must be [experts, K/32, N] for K-major layout");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 3,
              "tasks must be [num_tasks, 3]");
  TORCH_CHECK(a_q.size(1) == k && a_scale.size(1) == k / 32,
              "activation shape mismatch");

  const int experts = static_cast<int>(packed_w.size(0));
  const int num_tasks = static_cast<int>(tasks.size(0));
  if (num_tasks == 0) return;
  auto descriptors = get_w4a8_tme_descriptors(
      packed_w.data_ptr<uint8_t>(), w_scale.data_ptr<float>(),
      experts, static_cast<int>(n), static_cast<int>(k));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  k32::m16_dual_n64_tme::launch_w4a8_grouped_m16_dual_n64_tme(
      descriptors.first, descriptors.second,
      a_q.data_ptr<uint8_t>(), a_scale.data_ptr<float>(),
      w_scale.data_ptr<float>(), output.data_ptr<float>(),
      expert_rows.data_ptr<int32_t>(), input_offsets.data_ptr<int32_t>(),
      output_offsets.data_ptr<int32_t>(),
      reinterpret_cast<const k32::grouped_contiguous::Task*>(
          tasks.data_ptr<int32_t>()),
      num_tasks, experts, static_cast<int>(n), static_cast<int>(k),
      nullptr, nullptr, stream);
}

void w4a8_grouped_m16_dual_n64_tme_w13(
    const at::Tensor& a_q,
    const at::Tensor& a_scale,
    const at::Tensor& packed_w,
    const at::Tensor& w_scale,
    const at::Tensor& expert_rows,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    const at::Tensor& tasks,
    at::Tensor relu2_q,
    at::Tensor relu2_scales,
    int64_t n,
    int64_t k) {
  check_musa(a_q, "a_q");
  check_musa(a_scale, "a_scale");
  check_musa(packed_w, "packed_w");
  check_musa(w_scale, "w_scale");
  check_musa(expert_rows, "expert_rows");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(tasks, "tasks");
  check_musa(relu2_q, "relu2_q");
  check_musa(relu2_scales, "relu2_scales");
  TORCH_CHECK(a_q.scalar_type() == at::kByte, "a_q must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat, "a_scale must be float32");
  TORCH_CHECK(packed_w.scalar_type() == at::kByte, "packed_w must be uint8");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be float32");
  TORCH_CHECK(expert_rows.scalar_type() == at::kInt, "expert_rows must be int32");
  TORCH_CHECK(input_offsets.scalar_type() == at::kInt,
              "input_offsets must be int32");
  TORCH_CHECK(output_offsets.scalar_type() == at::kInt,
              "output_offsets must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(relu2_q.scalar_type() == at::kByte, "relu2_q must be uint8");
  TORCH_CHECK(relu2_scales.scalar_type() == at::kFloat,
              "relu2_scales must be float32");
  TORCH_CHECK(n % 128 == 0 && k % 32 == 0, "N must be 128-aligned, K 32-aligned");
  TORCH_CHECK(packed_w.dim() == 3 && packed_w.size(1) == n &&
                  packed_w.size(2) == k / 2,
              "packed_w must be [experts, N, K/2]");
  TORCH_CHECK(w_scale.dim() == 3 && w_scale.size(1) == k / 32 &&
                  w_scale.size(2) == n,
              "w_scale must be [experts, K/32, N] for K-major layout");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 3,
              "tasks must be [num_tasks, 3]");
  TORCH_CHECK(a_q.size(1) == k && a_scale.size(1) == k / 32,
              "activation shape mismatch");
  TORCH_CHECK(relu2_q.dim() == 2 && relu2_q.size(1) == n,
              "relu2_q must be [rows, N]");
  TORCH_CHECK(relu2_scales.dim() == 2 && relu2_scales.size(1) == n / 32,
              "relu2_scales must be [rows, N/32]");

  const int experts = static_cast<int>(packed_w.size(0));
  const int num_tasks = static_cast<int>(tasks.size(0));
  if (num_tasks == 0) return;
  auto descriptors = get_w4a8_tme_descriptors(
      packed_w.data_ptr<uint8_t>(), w_scale.data_ptr<float>(),
      experts, static_cast<int>(n), static_cast<int>(k));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  k32::m16_dual_n64_tme_w13::launch_w4a8_grouped_m16_dual_n64_tme_w13(
      descriptors.first, descriptors.second,
      a_q.data_ptr<uint8_t>(), a_scale.data_ptr<float>(),
      relu2_q.data_ptr<uint8_t>(), relu2_scales.data_ptr<float>(),
      expert_rows.data_ptr<int32_t>(), input_offsets.data_ptr<int32_t>(),
      output_offsets.data_ptr<int32_t>(),
      reinterpret_cast<const k32::grouped_contiguous::Task*>(
          tasks.data_ptr<int32_t>()),
      num_tasks, experts, static_cast<int>(n), static_cast<int>(k), stream);
}

void w4a8_grouped_m16_n64_relu2_mxfp8(
    const at::Tensor& a_q,
    const at::Tensor& a_scale,
    const at::Tensor& packed_w,
    const at::Tensor& w_scale,
    const at::Tensor& expert_rows,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    const at::Tensor& tasks,
    at::Tensor relu2_q,
    at::Tensor relu2_scales,
    int64_t n,
    int64_t k) {
  check_musa(a_q, "a_q");
  check_musa(a_scale, "a_scale");
  check_musa(packed_w, "packed_w");
  check_musa(w_scale, "w_scale");
  check_musa(expert_rows, "expert_rows");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(tasks, "tasks");
  check_musa(relu2_q, "relu2_q");
  check_musa(relu2_scales, "relu2_scales");
  TORCH_CHECK(a_q.scalar_type() == at::kByte, "a_q must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat, "a_scale must be float32");
  TORCH_CHECK(packed_w.scalar_type() == at::kByte, "packed_w must be uint8");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be float32");
  TORCH_CHECK(expert_rows.scalar_type() == at::kInt, "expert_rows must be int32");
  TORCH_CHECK(input_offsets.scalar_type() == at::kInt,
              "input_offsets must be int32");
  TORCH_CHECK(output_offsets.scalar_type() == at::kInt,
              "output_offsets must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(relu2_q.scalar_type() == at::kByte, "relu2_q must be uint8");
  TORCH_CHECK(relu2_scales.scalar_type() == at::kFloat,
              "relu2_scales must be float32");
  TORCH_CHECK(n % 64 == 0 && k % 32 == 0, "N must be 64-aligned, K 32-aligned");
  TORCH_CHECK(packed_w.dim() == 3 && packed_w.size(1) == n &&
                  packed_w.size(2) == k / 2,
              "packed_w must be [experts, N, K/2]");
  TORCH_CHECK(w_scale.dim() == 3 && w_scale.size(1) == k / 32 &&
                  w_scale.size(2) == n,
              "w_scale must be [experts, K/32, N]");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 3,
              "tasks must be [num_tasks, 3]");
  TORCH_CHECK(a_q.size(1) == k && a_scale.size(1) == k / 32,
              "activation shape mismatch");
  TORCH_CHECK(relu2_q.dim() == 2 && relu2_q.size(1) == n,
              "relu2_q must be [rows, N]");
  TORCH_CHECK(relu2_scales.dim() == 2 && relu2_scales.size(1) == n / 32,
              "relu2_scales must be [rows, N/32]");

  const int experts = static_cast<int>(packed_w.size(0));
  const int num_tasks = static_cast<int>(tasks.size(0));
  k32::m16_n64::launch_m16_n64_relu2_mxfp8(
      a_q.data_ptr<uint8_t>(), packed_w.data_ptr<uint8_t>(),
      a_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
      relu2_q.data_ptr<uint8_t>(), relu2_scales.data_ptr<float>(),
      expert_rows.data_ptr<int32_t>(), input_offsets.data_ptr<int32_t>(),
      output_offsets.data_ptr<int32_t>(),
      reinterpret_cast<const k32::grouped_contiguous::Task*>(
          tasks.data_ptr<int32_t>()),
      num_tasks, experts, static_cast<int>(n), static_cast<int>(k));
}


void w4a8_grouped_m16_pair_m(
    const at::Tensor& a_q,
    const at::Tensor& a_scale,
    const at::Tensor& packed_w,
    const at::Tensor& w_scale,
    const at::Tensor& expert_rows,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    const at::Tensor& tasks,
    at::Tensor output,
    int64_t n,
    int64_t k) {
  check_musa(a_q, "a_q");
  check_musa(a_scale, "a_scale");
  check_musa(packed_w, "packed_w");
  check_musa(w_scale, "w_scale");
  check_musa(expert_rows, "expert_rows");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(tasks, "tasks");
  check_musa(output, "output");
  TORCH_CHECK(a_q.scalar_type() == at::kByte, "a_q must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat, "a_scale must be fp32");
  TORCH_CHECK(packed_w.scalar_type() == at::kByte, "packed_w must be uint8");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be fp32");
  TORCH_CHECK(expert_rows.scalar_type() == at::kInt, "expert_rows must be int32");
  TORCH_CHECK(input_offsets.scalar_type() == at::kInt,
              "input_offsets must be int32");
  TORCH_CHECK(output_offsets.scalar_type() == at::kInt,
              "output_offsets must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be fp32");
  TORCH_CHECK(n % 64 == 0 && k % 32 == 0, "N must be 64-aligned, K 32-aligned");
  TORCH_CHECK(packed_w.dim() == 3 && packed_w.size(1) == n &&
                  packed_w.size(2) == k / 2,
              "packed_w must be [experts, N, K/2]");
  TORCH_CHECK(w_scale.dim() == 3 && w_scale.size(1) == k / 32 &&
                  w_scale.size(2) == n,
              "w_scale must be [experts, K/32, N]");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 3,
              "tasks must be [num_tasks, 3]");
  TORCH_CHECK(a_q.size(1) == k && a_scale.size(1) == k / 32,
              "activation shape mismatch");
  const int experts = static_cast<int>(packed_w.size(0));
  const int num_tasks = static_cast<int>(tasks.size(0));
  if (num_tasks == 0) return;
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  k32::m16_pair_m::w4a8_grouped_m16_pair_m_kernel
      <<<num_tasks, 128, 0, stream>>>(
          a_q.data_ptr<uint8_t>(), packed_w.data_ptr<uint8_t>(),
          a_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
          output.data_ptr<float>(), expert_rows.data_ptr<int32_t>(),
          input_offsets.data_ptr<int32_t>(), output_offsets.data_ptr<int32_t>(),
          reinterpret_cast<const k32::grouped_contiguous::Task*>(
              tasks.data_ptr<int32_t>()),
          experts, static_cast<int>(n), static_cast<int>(k));
}




void router_gemm_shared(
    const at::Tensor& hidden,
    const at::Tensor& weight,
    at::Tensor output) {
  check_musa(hidden, "hidden");
  check_musa(weight, "weight");
  check_musa(output, "output");
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16, "hidden must be bf16");
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be bf16");
  TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be fp32");
  TORCH_CHECK(hidden.dim() == 2 && weight.dim() == 2 && output.dim() == 2,
              "hidden/weight/output must be 2D");
  const int tokens = static_cast<int>(hidden.size(0));
  const int hidden_size = static_cast<int>(hidden.size(1));
  const int experts = static_cast<int>(weight.size(0));
  TORCH_CHECK(weight.size(1) == hidden_size, "weight hidden mismatch");
  TORCH_CHECK(output.size(0) == tokens && output.size(1) == experts,
              "output shape mismatch");
  TORCH_CHECK(tokens <= k32::router::kRouterMaxTokens,
              "router GEMM supports at most 16 tokens");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  k32::router::launch_router_gemm(
      reinterpret_cast<const __mt_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<const __mt_bfloat16*>(weight.data_ptr()),
      output.data_ptr<float>(), tokens, experts, hidden_size, stream);
}




void w4a8_grouped_m16_n64_ksplit(
    const at::Tensor& a_q,
    const at::Tensor& a_scale,
    const at::Tensor& packed_w,
    const at::Tensor& w_scale,
    const at::Tensor& expert_rows,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    const at::Tensor& tasks,
    at::Tensor partial,
    at::Tensor output,
    int64_t n,
    int64_t k,
    int64_t k_split,
    int64_t max_padded,
    bool skip_reduce,
    int64_t row_min,
    int64_t row_max) {
  check_musa(a_q, "a_q");
  check_musa(a_scale, "a_scale");
  check_musa(packed_w, "packed_w");
  check_musa(w_scale, "w_scale");
  check_musa(expert_rows, "expert_rows");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(tasks, "tasks");
  check_musa(partial, "partial");
  check_musa(output, "output");
  TORCH_CHECK(a_q.scalar_type() == at::kByte, "a_q must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat, "a_scale must be fp32");
  TORCH_CHECK(packed_w.scalar_type() == at::kByte, "packed_w must be uint8");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be fp32");
  TORCH_CHECK(expert_rows.scalar_type() == at::kInt,
              "expert_rows must be int32");
  TORCH_CHECK(input_offsets.scalar_type() == at::kInt,
              "input_offsets must be int32");
  TORCH_CHECK(output_offsets.scalar_type() == at::kInt,
              "output_offsets must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(partial.scalar_type() == at::kFloat, "partial must be fp32");
  TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be fp32");
  TORCH_CHECK(n % 64 == 0 && k % 32 == 0, "N must be 64-aligned, K 32-aligned");
  TORCH_CHECK(k_split > 0 && (k / 32) % k_split == 0,
              "K blocks must be divisible by k_split");
  TORCH_CHECK(packed_w.dim() == 3 && packed_w.size(1) == n &&
                  packed_w.size(2) == k / 2,
              "packed_w must be [experts, N, K/2]");
  TORCH_CHECK(w_scale.dim() == 3 && w_scale.size(1) == k / 32 &&
                  w_scale.size(2) == n,
              "w_scale must be [experts, K/32, N]");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 3,
              "tasks must be [num_tasks, 3]");
  TORCH_CHECK(a_q.size(1) == k && a_scale.size(1) == k / 32,
              "activation shape mismatch");
  TORCH_CHECK(partial.numel() >= k_split * max_padded * n,
              "partial buffer is too small");
  const int experts = static_cast<int>(packed_w.size(0));
  const int num_tasks = static_cast<int>(tasks.size(0));
  if (num_tasks == 0) return;
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  k32::m16_n64_direct::launch_m16_n64_ksplit_direct(
      a_q.data_ptr<uint8_t>(), packed_w.data_ptr<uint8_t>(),
      a_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
      partial.data_ptr<float>(), output.data_ptr<float>(),
      expert_rows.data_ptr<int32_t>(), input_offsets.data_ptr<int32_t>(),
      output_offsets.data_ptr<int32_t>(),
      reinterpret_cast<const k32::grouped_contiguous::Task*>(
          tasks.data_ptr<int32_t>()),
      num_tasks, experts, static_cast<int>(n), static_cast<int>(k),
      static_cast<int>(k_split), static_cast<int>(max_padded), stream,
      skip_reduce, static_cast<int>(row_min), static_cast<int>(row_max));
}


void w4a8_grouped_m32_n64_ksplit(
    const at::Tensor& a_q,
    const at::Tensor& a_scale,
    const at::Tensor& packed_w,
    const at::Tensor& w_scale,
    const at::Tensor& expert_rows,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    const at::Tensor& tasks,
    at::Tensor partial,
    at::Tensor output,
    int64_t n,
    int64_t k,
    int64_t k_split,
    int64_t max_padded,
    bool skip_reduce,
    int64_t row_min,
    int64_t row_max) {
  check_musa(a_q, "a_q");
  check_musa(a_scale, "a_scale");
  check_musa(packed_w, "packed_w");
  check_musa(w_scale, "w_scale");
  check_musa(expert_rows, "expert_rows");
  check_musa(input_offsets, "input_offsets");
  check_musa(output_offsets, "output_offsets");
  check_musa(tasks, "tasks");
  check_musa(partial, "partial");
  check_musa(output, "output");
  TORCH_CHECK(a_q.scalar_type() == at::kByte, "a_q must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat, "a_scale must be fp32");
  TORCH_CHECK(packed_w.scalar_type() == at::kByte, "packed_w must be uint8");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be fp32");
  TORCH_CHECK(expert_rows.scalar_type() == at::kInt,
              "expert_rows must be int32");
  TORCH_CHECK(input_offsets.scalar_type() == at::kInt,
              "input_offsets must be int32");
  TORCH_CHECK(output_offsets.scalar_type() == at::kInt,
              "output_offsets must be int32");
  TORCH_CHECK(tasks.scalar_type() == at::kInt, "tasks must be int32");
  TORCH_CHECK(partial.scalar_type() == at::kFloat, "partial must be fp32");
  TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be fp32");
  TORCH_CHECK(n % 64 == 0 && k % 32 == 0, "N must be 64-aligned, K 32-aligned");
  TORCH_CHECK(k_split > 0 && (k / 32) % k_split == 0,
              "K blocks must be divisible by k_split");
  TORCH_CHECK(packed_w.dim() == 3 && packed_w.size(1) == n &&
                  packed_w.size(2) == k / 2,
              "packed_w must be [experts, N, K/2]");
  TORCH_CHECK(w_scale.dim() == 3 && w_scale.size(1) == k / 32 &&
                  w_scale.size(2) == n,
              "w_scale must be [experts, K/32, N]");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 3,
              "tasks must be [num_tasks, 3]");
  TORCH_CHECK(a_q.size(1) == k && a_scale.size(1) == k / 32,
              "activation shape mismatch");
  TORCH_CHECK(partial.numel() >= k_split * max_padded * n,
              "partial buffer is too small");
  const int experts = static_cast<int>(packed_w.size(0));
  const int num_tasks = static_cast<int>(tasks.size(0));
  if (num_tasks == 0) return;
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  k32::m32_n64_direct::launch_m32_n64_ksplit_direct(
      a_q.data_ptr<uint8_t>(), packed_w.data_ptr<uint8_t>(),
      a_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
      partial.data_ptr<float>(), output.data_ptr<float>(),
      expert_rows.data_ptr<int32_t>(), input_offsets.data_ptr<int32_t>(),
      output_offsets.data_ptr<int32_t>(),
      reinterpret_cast<const k32::grouped_contiguous::Task*>(
          tasks.data_ptr<int32_t>()),
      num_tasks, experts, static_cast<int>(n), static_cast<int>(k),
      static_cast<int>(k_split), static_cast<int>(max_padded), stream,
      skip_reduce, static_cast<int>(row_min), static_cast<int>(row_max));
}

void route_rmsnorm_normalize(
    const at::Tensor& expert_out,
    const at::Tensor& expert_ids,
    const at::Tensor& norm_scales,
    at::Tensor normalized_out,
    int64_t hidden,
    int64_t num_experts,
    double eps) {
  check_musa(expert_out, "expert_out");
  check_musa(expert_ids, "expert_ids");
  check_musa(norm_scales, "norm_scales");
  check_musa(normalized_out, "normalized_out");
  TORCH_CHECK(expert_out.scalar_type() == at::kFloat, "expert_out must be fp32");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt, "expert_ids must be int32");
  TORCH_CHECK(norm_scales.scalar_type() == at::kFloat,
              "norm_scales must be fp32");
  TORCH_CHECK(normalized_out.scalar_type() == at::kFloat,
              "normalized_out must be fp32");
  TORCH_CHECK(expert_out.dim() == 2 && expert_out.size(1) == hidden,
              "expert_out must be [routes, hidden]");
  TORCH_CHECK(expert_ids.numel() == expert_out.size(0),
              "expert_ids shape mismatch");
  TORCH_CHECK(norm_scales.dim() == 2 && norm_scales.size(0) == num_experts &&
                  norm_scales.size(1) == hidden,
              "norm_scales must be [num_experts, hidden]");
  const int routes = static_cast<int>(expert_out.size(0));
  if (routes == 0) return;
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::route_rmsnorm_normalize_kernel
      <<<routes, ergo_musa::kRouteThreads, 0, stream>>>(
          expert_out.data_ptr<float>(), expert_ids.data_ptr<int32_t>(),
          norm_scales.data_ptr<float>(), normalized_out.data_ptr<float>(),
          routes, static_cast<int>(hidden), static_cast<int>(num_experts),
          static_cast<float>(eps));
}

void route_rmsnorm_normalize_packed(
    const at::Tensor& expert_out,
    const at::Tensor& expert_ids,
    const at::Tensor& norm_scales,
    at::Tensor normalized_out,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t hidden,
    int64_t num_experts,
    double eps) {
  check_musa(expert_out, "expert_out");
  check_musa(expert_ids, "expert_ids");
  check_musa(norm_scales, "norm_scales");
  check_musa(normalized_out, "normalized_out");
  check_musa(counts, "counts");
  TORCH_CHECK(expert_out.scalar_type() == at::kFloat,
              "expert_out must be fp32");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt,
              "expert_ids must be int32");
  TORCH_CHECK(norm_scales.scalar_type() == at::kFloat,
              "norm_scales must be fp32");
  TORCH_CHECK(normalized_out.scalar_type() == at::kFloat,
              "normalized_out must be fp32");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(expert_out.dim() == 2 && expert_out.size(1) == hidden,
              "expert_out must be [routes, hidden]");
  TORCH_CHECK(expert_ids.numel() == expert_out.size(0),
              "expert_ids shape mismatch");
  TORCH_CHECK(norm_scales.dim() == 2 && norm_scales.size(0) == num_experts &&
                  norm_scales.size(1) == hidden,
              "norm_scales must be [num_experts, hidden]");
  const int routes = static_cast<int>(expert_out.size(0));
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(experts > 0 && routes == experts * max_rows_per_expert,
              "packed rows/counts shape mismatch");
  if (routes == 0) return;
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::route_rmsnorm_normalize(
      expert_out.data_ptr<float>(), expert_ids.data_ptr<int32_t>(),
      norm_scales.data_ptr<float>(), normalized_out.data_ptr<float>(),
      routes, static_cast<int>(hidden), static_cast<int>(num_experts),
      static_cast<float>(eps), stream, counts.data_ptr<int32_t>(),
      static_cast<int>(max_rows_per_expert));
}

void route_rmsnorm_normalize_ksplit_packed_bf16(
    const at::Tensor& partial,
    const at::Tensor& expert_ids,
    const at::Tensor& norm_scales,
    at::Tensor normalized_out,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t hidden,
    int64_t num_experts,
    double eps,
    int64_t k_split) {
  check_musa(partial, "partial");
  check_musa(expert_ids, "expert_ids");
  check_musa(norm_scales, "norm_scales");
  check_musa(normalized_out, "normalized_out");
  check_musa(counts, "counts");
  TORCH_CHECK(partial.scalar_type() == at::kFloat, "partial must be fp32");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt,
              "expert_ids must be int32");
  TORCH_CHECK(norm_scales.scalar_type() == at::kFloat,
              "norm_scales must be fp32");
  TORCH_CHECK(normalized_out.scalar_type() == at::kBFloat16,
              "normalized_out must be bf16");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(hidden == 8192, "fused packed RMSNorm expects hidden=8192");
  TORCH_CHECK(k_split > 0, "k_split must be positive");
  const int experts = static_cast<int>(counts.numel());
  const int routes = experts * static_cast<int>(max_rows_per_expert);
  TORCH_CHECK(partial.dim() == 3 && partial.size(0) == k_split &&
                  partial.size(1) == routes && partial.size(2) == hidden,
              "partial must be [k_split, rows, hidden]");
  TORCH_CHECK(expert_ids.numel() == routes, "expert_ids shape mismatch");
  TORCH_CHECK(norm_scales.dim() == 2 && norm_scales.size(0) == num_experts &&
                  norm_scales.size(1) == hidden,
              "norm_scales must be [num_experts, hidden]");
  TORCH_CHECK(normalized_out.numel() == routes * hidden,
              "normalized_out shape mismatch");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::route_rmsnorm_normalize_ksplit_bf16(
      partial.data_ptr<float>(), expert_ids.data_ptr<int32_t>(),
      norm_scales.data_ptr<float>(),
      reinterpret_cast<__mt_bfloat16*>(normalized_out.data_ptr()),
      routes, static_cast<int>(hidden), static_cast<int>(num_experts),
      static_cast<float>(eps), static_cast<int>(k_split),
      counts.data_ptr<int32_t>(), static_cast<int>(max_rows_per_expert),
      stream);
}

void route_rmsnorm_normalize_packed_bf16(
    const at::Tensor& expert_out,
    const at::Tensor& expert_ids,
    const at::Tensor& norm_scales,
    at::Tensor normalized_out,
    const at::Tensor& counts,
    int64_t max_rows_per_expert,
    int64_t hidden,
    int64_t num_experts,
    double eps) {
  check_musa(expert_out, "expert_out");
  check_musa(expert_ids, "expert_ids");
  check_musa(norm_scales, "norm_scales");
  check_musa(normalized_out, "normalized_out");
  check_musa(counts, "counts");
  TORCH_CHECK(expert_out.scalar_type() == at::kFloat,
              "expert_out must be fp32");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt,
              "expert_ids must be int32");
  TORCH_CHECK(norm_scales.scalar_type() == at::kFloat,
              "norm_scales must be fp32");
  TORCH_CHECK(normalized_out.scalar_type() == at::kBFloat16,
              "normalized_out must be bf16");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts must be int32");
  TORCH_CHECK(expert_out.dim() == 2 && expert_out.size(1) == hidden,
              "expert_out must be [routes, hidden]");
  TORCH_CHECK(expert_ids.numel() == expert_out.size(0),
              "expert_ids shape mismatch");
  TORCH_CHECK(norm_scales.dim() == 2 && norm_scales.size(0) == num_experts &&
                  norm_scales.size(1) == hidden,
              "norm_scales must be [num_experts, hidden]");
  const int routes = static_cast<int>(expert_out.size(0));
  const int experts = static_cast<int>(counts.numel());
  TORCH_CHECK(experts > 0 && routes == experts * max_rows_per_expert,
              "packed rows/counts shape mismatch");
  if (routes == 0) return;
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::route_rmsnorm_normalize_bf16(
      expert_out.data_ptr<float>(), expert_ids.data_ptr<int32_t>(),
      norm_scales.data_ptr<float>(),
      reinterpret_cast<__mt_bfloat16*>(normalized_out.data_ptr()),
      routes, static_cast<int>(hidden), static_cast<int>(num_experts),
      static_cast<float>(eps), stream, counts.data_ptr<int32_t>(),
      static_cast<int>(max_rows_per_expert));
}

at::Tensor rms_norm_fp32(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps) {
  check_musa(x, "x");
  check_musa(weight, "weight");
  TORCH_CHECK(x.dim() == 2, "x must be [rows, width]");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1),
              "weight must be [width]");
  const bool input_bf16 = x.scalar_type() == at::kBFloat16;
  TORCH_CHECK(input_bf16 || x.scalar_type() == at::kFloat,
              "x must be bf16 or float32");
  TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be float32");
  auto output = at::empty(x.sizes(), x.options().dtype(at::kFloat));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::rms_norm_fp32(
      x.data_ptr(), weight.data_ptr<float>(), output.data_ptr<float>(),
      static_cast<int>(x.size(0)), static_cast<int>(x.size(1)),
      static_cast<float>(eps), input_bf16, stream);
  return output;
}

at::Tensor residual_blend(
    const at::Tensor& branch,
    const at::Tensor& residual,
    const at::Tensor& branch_coefficient,
    const at::Tensor& residual_coefficient) {
  check_musa(branch, "branch");
  check_musa(residual, "residual");
  check_musa(branch_coefficient, "branch_coefficient");
  check_musa(residual_coefficient, "residual_coefficient");
  TORCH_CHECK(branch.dim() == 2 && residual.sizes() == branch.sizes(),
              "branch/residual shape mismatch");
  TORCH_CHECK(branch.scalar_type() == at::kFloat &&
                  residual.scalar_type() == at::kFloat,
              "branch/residual must be float32");
  TORCH_CHECK(branch_coefficient.dim() == 1 &&
                  branch_coefficient.size(0) == branch.size(1) &&
                  residual_coefficient.sizes() == branch_coefficient.sizes(),
              "coefficient shape mismatch");
  TORCH_CHECK(branch_coefficient.scalar_type() == at::kFloat &&
                  residual_coefficient.scalar_type() == at::kFloat,
              "coefficients must be float32");
  auto output = at::empty(branch.sizes(), branch.options().dtype(at::kFloat));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::residual_blend(
      branch.data_ptr<float>(), residual.data_ptr<float>(),
      branch_coefficient.data_ptr<float>(),
      residual_coefficient.data_ptr<float>(), output.data_ptr<float>(),
      static_cast<int>(branch.size(0)), static_cast<int>(branch.size(1)),
      stream);
  return output;
}

at::Tensor relu2_bf16(const at::Tensor& x) {
  check_musa(x, "x");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bf16");
  auto output = at::empty(x.sizes(), x.options().dtype(at::kBFloat16));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  ergo_musa::relu2_bf16(
      reinterpret_cast<const __mt_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__mt_bfloat16*>(output.data_ptr()),
      x.numel(), stream);
  return output;
}

}  // namespace

TORCH_LIBRARY(ergo_musa, m) {
  m.def("rms_norm_fp32(Tensor x, Tensor weight, float eps) -> Tensor");
  m.impl("rms_norm_fp32", torch::kMUSA, &rms_norm_fp32);
  m.def(
      "residual_blend(Tensor branch, Tensor residual, "
      "Tensor branch_coefficient, Tensor residual_coefficient) -> Tensor");
  m.impl("residual_blend", torch::kMUSA, &residual_blend);
  m.def("relu2_bf16(Tensor x) -> Tensor");
  m.impl("relu2_bf16", torch::kMUSA, &relu2_bf16);
  m.def(
      "quant_mxfp8(Tensor input, Tensor(a!) q, Tensor(b!) scales, "
      "int rows, int width) -> ()");
  m.impl("quant_mxfp8", torch::kMUSA, &quant_mxfp8);
  m.def(
      "quant_mxfp8_dynamic(Tensor input, Tensor(a!) q, Tensor(b!) scales, "
      "Tensor total_rows, int max_rows, int width) -> ()");
  m.impl("quant_mxfp8_dynamic", torch::kMUSA, &quant_mxfp8_dynamic);
  m.def(
      "quant_mxfp8_dynamic_bf16(Tensor input, Tensor(a!) q, "
      "Tensor(b!) scales, Tensor total_rows, int max_rows, int width) -> ()");
  m.impl(
      "quant_mxfp8_dynamic_bf16", torch::kMUSA,
      &quant_mxfp8_dynamic_bf16);
  m.def(
      "relu2_mxfp8_dynamic(Tensor up, Tensor(a!) activated, Tensor(b!) q, "
      "Tensor(c!) scales, Tensor total_rows, int max_rows, int intermediate) "
      "-> ()");
  m.impl("relu2_mxfp8_dynamic", torch::kMUSA, &relu2_mxfp8_dynamic);
  m.def(
      "relu2_mxfp8_dynamic_noact(Tensor up, Tensor(a!) q, Tensor(b!) scales, "
      "Tensor total_rows, int max_rows, int intermediate) -> ()");
  m.impl(
      "relu2_mxfp8_dynamic_noact", torch::kMUSA,
      &relu2_mxfp8_dynamic_noact);
  m.def(
      "quant_mxfp8_packed(Tensor input, Tensor(a!) q, Tensor(b!) scales, "
      "Tensor counts, int max_rows_per_expert, int width) -> ()");
  m.impl("quant_mxfp8_packed", torch::kMUSA, &quant_mxfp8_packed);
  m.def(
      "quant_mxfp8_packed_bf16(Tensor input, Tensor(a!) q, "
      "Tensor(b!) scales, Tensor counts, int max_rows_per_expert, int width) "
      "-> ()");
  m.impl(
      "quant_mxfp8_packed_bf16", torch::kMUSA,
      &quant_mxfp8_packed_bf16);
  m.def(
      "relu2_mxfp8_packed(Tensor up, Tensor(a!) activated, Tensor(b!) q, "
      "Tensor(c!) scales, Tensor counts, int max_rows_per_expert, "
      "int intermediate) -> ()");
  m.impl("relu2_mxfp8_packed", torch::kMUSA, &relu2_mxfp8_packed);
  m.def(
      "relu2_mxfp8_packed_noact(Tensor up, Tensor(a!) q, Tensor(b!) scales, "
      "Tensor counts, int max_rows_per_expert, int intermediate) -> ()");
  m.impl(
      "relu2_mxfp8_packed_noact", torch::kMUSA,
      &relu2_mxfp8_packed_noact);
  m.def(
      "relu2_mxfp8_ksplit_packed(Tensor partial, Tensor(a!) q, "
      "Tensor(b!) scales, Tensor counts, int max_rows_per_expert, "
      "int intermediate, int k_split) -> ()");
  m.impl(
      "relu2_mxfp8_ksplit_packed", torch::kMUSA,
      &relu2_mxfp8_ksplit_packed);
  m.def(
      "gather_packed_compact(Tensor packed, Tensor counts, "
      "Tensor src_offsets, Tensor dst_offsets, Tensor(a!) compact, "
      "Tensor(b!) compact_ids, int max_rows, int hidden) -> ()");
  m.impl("gather_packed_compact", torch::kMUSA, &gather_packed_compact);
  m.def(
      "scatter_packed_compact(Tensor compact, Tensor counts, "
      "Tensor src_offsets, Tensor dst_offsets, Tensor(a!) packed, "
      "int max_rows, int hidden) -> ()");
  m.impl("scatter_packed_compact", torch::kMUSA, &scatter_packed_compact);
  m.def(
      "route_layout(Tensor topk_ids, int num_experts, int max_m_tiles, "
      "int n_tiles, Tensor counts, Tensor padded, Tensor input_offsets, "
      "Tensor output_offsets, Tensor route_rows, Tensor tasks, "
      "Tensor total_padded, Tensor route_counter) -> ()");
  m.impl("route_layout", torch::kMUSA, &route_layout);
  m.def(
      "build_tasks(Tensor counts, int num_experts, int max_m_tiles, "
      "int n_tiles, Tensor tasks) -> ()");
  m.impl("build_tasks", torch::kMUSA, &build_tasks);
  m.def(
      "scatter_rows(Tensor hidden, Tensor topk_ids, Tensor route_rows, "
      "Tensor output_offsets, Tensor(a!) output, int topk, int hidden_size) "
      "-> ()");
  m.impl("scatter_rows", torch::kMUSA, &scatter_rows);
  m.def(
      "gather_routes(Tensor expert_output, Tensor topk_ids, Tensor route_rows, "
      "Tensor output_offsets, Tensor(a!) route_output, int topk, "
      "int hidden_size) -> ()");
  m.impl("gather_routes", torch::kMUSA, &gather_routes);
  m.def(
      "relu2_mxfp8(Tensor up, Tensor(a!) activated, Tensor(b!) q, "
      "Tensor(c!) scales, int rows, int intermediate) -> ()");
  m.impl("relu2_mxfp8", torch::kMUSA, &relu2_mxfp8);
  m.def(
      "route_rmsnorm_weighted_sum(Tensor expert_out, Tensor expert_ids, "
      "Tensor route_weights, Tensor norm_scales, "
      "Tensor(a!) normalized_scratch, Tensor(b!) output, int topk, "
      "int hidden, int num_experts, float eps) -> ()");
  m.impl(
      "route_rmsnorm_weighted_sum", torch::kMUSA,
      &route_rmsnorm_weighted_sum);
  m.def(
      "w4a8_grouped_m16_n64(Tensor a_q, Tensor a_scale, Tensor packed_w, "
      "Tensor w_scale, Tensor expert_rows, Tensor input_offsets, "
      "Tensor output_offsets, Tensor tasks, Tensor(a!) output, int n, "
      "int k) -> ()");
  m.impl(
      "w4a8_grouped_m16_n64", torch::kMUSA,
      &w4a8_grouped_m16_n64);
  m.def(
      "w4a8_grouped_m16_dual_n64_tme(Tensor a_q, Tensor a_scale, "
      "Tensor packed_w, Tensor w_scale, Tensor expert_rows, "
      "Tensor input_offsets, Tensor output_offsets, Tensor tasks, "
      "Tensor(a!) output, int n, int k) -> ()");
  m.impl(
      "w4a8_grouped_m16_dual_n64_tme", torch::kMUSA,
      &w4a8_grouped_m16_dual_n64_tme);
  m.def(
      "w4a8_grouped_m16_dual_n64_tme_w13(Tensor a_q, Tensor a_scale, "
      "Tensor packed_w, Tensor w_scale, Tensor expert_rows, "
      "Tensor input_offsets, Tensor output_offsets, Tensor tasks, "
      "Tensor(a!) relu2_q, Tensor(b!) relu2_scales, int n, int k) -> ()");
  m.impl(
      "w4a8_grouped_m16_dual_n64_tme_w13", torch::kMUSA,
      &w4a8_grouped_m16_dual_n64_tme_w13);
  m.def(
      "w4a8_grouped_m16_n64_relu2_mxfp8(Tensor a_q, Tensor a_scale, "
      "Tensor packed_w, Tensor w_scale, Tensor expert_rows, "
      "Tensor input_offsets, Tensor output_offsets, Tensor tasks, "
      "Tensor(a!) relu2_q, Tensor(b!) relu2_scales, int n, int k) -> ()");
  m.impl(
      "w4a8_grouped_m16_n64_relu2_mxfp8", torch::kMUSA,
      &w4a8_grouped_m16_n64_relu2_mxfp8);
  m.def(
      "w4a8_grouped_m16_pair_m(Tensor a_q, Tensor a_scale, "
      "Tensor packed_w, Tensor w_scale, Tensor expert_rows, "
      "Tensor input_row_offsets, Tensor output_row_offsets, Tensor tasks, "
      "Tensor(a!) output, int n, int k) -> ()");
  m.impl(
      "w4a8_grouped_m16_pair_m", torch::kMUSA,
      &w4a8_grouped_m16_pair_m);
  m.def(
      "router_gemm_shared(Tensor hidden, Tensor weight, Tensor(a!) output) -> ()");
  m.impl("router_gemm_shared", torch::kMUSA, &router_gemm_shared);
  m.def(
      "w4a8_grouped_m16_n64_ksplit(Tensor a_q, Tensor a_scale, "
      "Tensor packed_w, Tensor w_scale, Tensor expert_rows, "
      "Tensor input_row_offsets, Tensor output_row_offsets, Tensor tasks, "
      "Tensor(a!) partial, Tensor(b!) output, int n, int k, int k_split, "
      "int max_padded, bool skip_reduce, int row_min=0, "
      "int row_max=2147483647) -> ()");
  m.impl(
      "w4a8_grouped_m16_n64_ksplit", torch::kMUSA,
      &w4a8_grouped_m16_n64_ksplit);
  m.def(
      "w4a8_grouped_m32_n64_ksplit(Tensor a_q, Tensor a_scale, "
      "Tensor packed_w, Tensor w_scale, Tensor expert_rows, "
      "Tensor input_row_offsets, Tensor output_row_offsets, Tensor tasks, "
      "Tensor(a!) partial, Tensor(b!) output, int n, int k, int k_split, "
      "int max_padded, bool skip_reduce, int row_min=0, "
      "int row_max=2147483647) -> ()");
  m.impl(
      "w4a8_grouped_m32_n64_ksplit", torch::kMUSA,
      &w4a8_grouped_m32_n64_ksplit);
  m.def(
      "route_rmsnorm_normalize(Tensor expert_out, Tensor expert_ids, "
      "Tensor norm_scales, Tensor(a!) normalized_out, int hidden, "
      "int num_experts, float eps) -> ()");
  m.impl(
      "route_rmsnorm_normalize", torch::kMUSA,
      &route_rmsnorm_normalize);
  m.def(
      "route_rmsnorm_normalize_packed(Tensor expert_out, Tensor expert_ids, "
      "Tensor norm_scales, Tensor(a!) normalized_out, Tensor counts, "
      "int max_rows_per_expert, int hidden, int num_experts, float eps) -> ()");
  m.impl(
      "route_rmsnorm_normalize_packed", torch::kMUSA,
      &route_rmsnorm_normalize_packed);
  m.def(
      "route_rmsnorm_normalize_ksplit_packed_bf16(Tensor partial, "
      "Tensor expert_ids, Tensor norm_scales, Tensor(a!) normalized_out, "
      "Tensor counts, int max_rows_per_expert, int hidden, int num_experts, "
      "float eps, int k_split) -> ()");
  m.impl(
      "route_rmsnorm_normalize_ksplit_packed_bf16", torch::kMUSA,
      &route_rmsnorm_normalize_ksplit_packed_bf16);
  m.def(
      "route_rmsnorm_normalize_packed_bf16(Tensor expert_out, "
      "Tensor expert_ids, Tensor norm_scales, Tensor(a!) normalized_out, "
      "Tensor counts, int max_rows_per_expert, int hidden, int num_experts, "
      "float eps) -> ()");
  m.impl(
      "route_rmsnorm_normalize_packed_bf16", torch::kMUSA,
      &route_rmsnorm_normalize_packed_bf16);
}
