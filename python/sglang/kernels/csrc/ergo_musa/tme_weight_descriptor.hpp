#pragma once

#include <musa.h>
#include <musa_runtime.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace k32::tme_raw {

// Host-created descriptor for globally packed W[E][N][K/2]. K is measured in
// original elements; dimension zero is packed bytes. Descriptors never enter
// the K loop and contain no box or tile state.
struct WeightDescriptor {
  MUtensorDescriptor value{};
  int n_total = 0;
  int k_total = 0;
  int experts = 0;
};

inline void check_driver(MUresult result, const char* operation) {
  if (result == MUSA_SUCCESS) return;
  const char* name = "unknown";
  const char* detail = "unknown";
  (void)muGetErrorName(result, &name);
  (void)muGetErrorString(result, &detail);
  throw std::runtime_error(std::string(operation) + ": " + name + " (" + detail + ")");
}

inline WeightDescriptor make_weight_descriptor(
    const uint8_t* packed_w, int experts, int n_total, int k_total) {
  if (packed_w == nullptr || experts <= 0 || n_total <= 0 || n_total % 128 != 0 ||
      k_total <= 0 || k_total % 32 != 0) {
    throw std::invalid_argument("TME raw packed-W shape contract failed");
  }
  WeightDescriptor result;
  result.n_total = n_total;
  result.k_total = k_total;
  result.experts = experts;
  const std::array<muuint64_t, 3> dims = {
      static_cast<muuint64_t>(k_total / 2),
      static_cast<muuint64_t>(n_total),
      static_cast<muuint64_t>(experts)};
  const std::array<muuint64_t, 2> strides = {
      static_cast<muuint64_t>(k_total / 2),
      static_cast<muuint64_t>(n_total) * static_cast<muuint64_t>(k_total / 2)};
  check_driver(muTensorDescriptorEncode(
                   &result.value, MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                   static_cast<muuint32_t>(dims.size()),
                   const_cast<uint8_t*>(packed_w), dims.data(), strides.data(),
                   MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE, 0),
               "muTensorDescriptorEncode packed-W[E,N,K/2]");
  return result;
}

}  // namespace k32::tme_raw
