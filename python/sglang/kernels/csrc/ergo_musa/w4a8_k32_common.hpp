#pragma once

#include <musa_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace k32 {

// Global storage is always packed MXFP4 E2M1: element 0 is the low nibble and
// element 1 is the high nibble. A is raw MXFP8 E4M3. Scales have one value per
// row and per independent 32-element K group.
inline __host__ __device__ uint8_t nibble(uint8_t packed, int element) {
  return (element & 1) ? static_cast<uint8_t>(packed >> 4)
                       : static_cast<uint8_t>(packed & 0x0f);
}

// Bit-exact E2M1 -> E4M3 conversion. All 16 E2M1 values (including both signed
// zero encodings) are exactly representable in E4M3. This is a table lookup per
// tile element; there is no persistent unpacked weight tensor.
inline __host__ __device__ uint8_t e2m1_to_e4m3_bits(uint8_t code) {
  constexpr uint8_t table[16] = {
      0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c,
      0x80, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8, 0xcc,
  };
  return table[code & 0x0f];
}

// Branchless-friendly equivalent of the table above.  E2M1 normals have
// exponent bias 1 and E4M3 has bias 7, so the exponent shifts by +6 and the
// single mantissa bit moves to bit 2.  The only special case is E2M1's
// subnormal (exp=0, mantissa=1), which is 2^-1 and therefore E4M3 0x30.
inline __host__ __device__ uint8_t e2m1_to_e4m3_bits_fast(uint8_t code) {
  const uint8_t value = code & 0x0f;
  const uint8_t sign = static_cast<uint8_t>((value & 0x08) << 4);
  const uint8_t exponent = static_cast<uint8_t>((value >> 1) & 0x03);
  const uint8_t mantissa = static_cast<uint8_t>(value & 0x01);
  const uint8_t normal = static_cast<uint8_t>(
      sign | ((exponent + 6) << 3) | (mantissa << 2));
  const uint8_t subnormal = static_cast<uint8_t>(
      sign | (mantissa ? 0x30 : 0x00));
  return exponent == 0 ? subnormal : normal;
}

inline __host__ __device__ float pow2_int(int exponent) {
  float value = 1.0f;
  if (exponent >= 0) {
    for (int i = 0; i < exponent; ++i) value *= 2.0f;
  } else {
    for (int i = 0; i < -exponent; ++i) value *= 0.5f;
  }
  return value;
}

// Numeric MXFP8 E4M3 decode for the correctness fallback and host-side input
// checks. Test inputs are finite, so exceptional E4M3 values are out of scope.
inline __host__ __device__ float e4m3_to_float(uint8_t raw) {
  const int exponent = (raw >> 3) & 0x0f;
  const int mantissa = raw & 0x07;
  float magnitude;
  if (exponent == 0) {
    magnitude = static_cast<float>(mantissa) * 0.001953125f;  // 2^-9
  } else {
    magnitude = (1.0f + static_cast<float>(mantissa) * 0.125f) *
                pow2_int(exponent - 7);
  }
  return (raw & 0x80) ? -magnitude : magnitude;
}

// Independent host reference: derives E2M1/E4M3 encodings arithmetically
// instead of using the device lookup table above.
inline double reference_e2m1_to_double(uint8_t code) {
  code &= 0x0f;
  const double sign = (code & 0x08) ? -1.0 : 1.0;
  const uint8_t magnitude_code = code & 0x07;
  if (magnitude_code == 0) return std::copysign(0.0, sign);
  if (magnitude_code == 1) return sign * 0.5;
  const int exponent_field = magnitude_code >> 1;
  const int mantissa = magnitude_code & 1;
  return sign * std::ldexp(1.0 + 0.5 * mantissa, exponent_field - 1);
}

inline uint8_t reference_e2m1_to_e4m3_bits(uint8_t code) {
  code &= 0x0f;
  const uint8_t sign = static_cast<uint8_t>((code & 0x08) << 4);
  const uint8_t magnitude_code = code & 0x07;
  if (magnitude_code == 0) return sign;
  if (magnitude_code == 1) return static_cast<uint8_t>(sign | 0x30);
  const uint8_t exponent = static_cast<uint8_t>((magnitude_code >> 1) + 6);
  return static_cast<uint8_t>(sign | (exponent << 3) |
                              ((magnitude_code & 1) << 2));
}

struct Problem {
  int m = 0;
  int n = 0;
  int k = 0;
  int blocks = 0;
  std::vector<uint8_t> a_q;       // [M,K], raw E4M3
  std::vector<uint8_t> packed_w;  // [N,K/2], low nibble first
  std::vector<float> a_scale;     // [M,K/32]
  std::vector<float> w_scale;     // [N,K/32]
  std::vector<float> reference;   // [M,N], explicit K32 double-precision oracle
};

inline std::vector<float> reference_w4a8(const Problem& problem) {
  const int blocks = problem.blocks;
  std::vector<float> output(problem.m * problem.n);
  for (int m = 0; m < problem.m; ++m) {
    for (int n = 0; n < problem.n; ++n) {
      double accumulator = 0.0;
      for (int block = 0; block < blocks; ++block) {
        double block_dot = 0.0;
        for (int lane = 0; lane < 32; ++lane) {
          const int column = block * 32 + lane;
          const double a =
              e4m3_to_float(problem.a_q[m * problem.k + column]);
          const uint8_t packed =
              problem.packed_w[n * (problem.k / 2) + column / 2];
          const double w =
              reference_e2m1_to_double(nibble(packed, column));
          block_dot += a * w;
        }
        // These products are applied outside each independent K32 dot. Never
        // merge neighboring block dots before applying their respective scales.
        const double scale = static_cast<double>(
                                 problem.a_scale[m * blocks + block]) *
                             static_cast<double>(
                                 problem.w_scale[n * blocks + block]);
        accumulator += block_dot * scale;
      }
      output[m * problem.n + n] = static_cast<float>(accumulator);
    }
  }
  return output;
}

// Deliberately invalid K64-style scale merge used as a negative control.
inline std::vector<float> reference_merged_k64_wrong(const Problem& problem) {
  const int blocks = problem.blocks;
  std::vector<float> output(problem.m * problem.n);
  for (int m = 0; m < problem.m; ++m) {
    for (int n = 0; n < problem.n; ++n) {
      double accumulator = 0.0;
      for (int block = 0; block < blocks; block += 2) {
        double merged_dot = 0.0;
        const int end = std::min(block + 2, blocks);
        for (int inner = block; inner < end; ++inner) {
          for (int lane = 0; lane < 32; ++lane) {
            const int column = inner * 32 + lane;
            const double a =
                e4m3_to_float(problem.a_q[m * problem.k + column]);
            const double w = reference_e2m1_to_double(nibble(
                problem.packed_w[n * (problem.k / 2) + column / 2], column));
            merged_dot += a * w;
          }
        }
        accumulator += merged_dot *
                       problem.a_scale[m * blocks + block] *
                       problem.w_scale[n * blocks + block];
      }
      output[m * problem.n + n] = static_cast<float>(accumulator);
    }
  }
  return output;
}

inline uint32_t mix32(uint32_t value) {
  value ^= value >> 16;
  value *= 0x7feb352du;
  value ^= value >> 15;
  value *= 0x846ca68bu;
  return value ^ (value >> 16);
}

inline Problem make_problem(int m, int n, int k) {
  if (m <= 0 || n <= 0 || k <= 0 || k % 32 != 0) {
    throw std::invalid_argument("shape requires M,N>0 and positive K%32==0");
  }
  Problem problem;
  problem.m = m;
  problem.n = n;
  problem.k = k;
  problem.blocks = k / 32;
  problem.a_q.resize(m * k);
  problem.packed_w.resize(n * k / 2);
  problem.a_scale.resize(m * problem.blocks);
  problem.w_scale.resize(n * problem.blocks);

  constexpr uint8_t a_values[] = {
      0x38, 0xb8, 0x30, 0x40, 0xb0, 0x3c, 0x44, 0xc0,
  };
  constexpr float scales[] = {0.125f, 0.25f, 0.5f, 1.0f,
                              2.0f,   4.0f,  8.0f, 16.0f};
  constexpr int a_value_count = sizeof(a_values) / sizeof(a_values[0]);
  constexpr int scale_count = sizeof(scales) / sizeof(scales[0]);

  for (int row = 0; row < m; ++row) {
    for (int column = 0; column < k; ++column) {
      const uint32_t hash = mix32(0x9e3779b9u ^ (row * 0x85ebca6bu) ^
                                  (column * 0xc2b2ae35u));
      problem.a_q[row * k + column] = a_values[(hash >> 16) % a_value_count];
    }
    for (int block = 0; block < problem.blocks; ++block) {
      problem.a_scale[row * problem.blocks + block] =
          scales[(row + 2 * block) % scale_count];
    }
  }
  for (int row = 0; row < n; ++row) {
    for (int column = 0; column < k; column += 2) {
      const uint8_t lo = static_cast<uint8_t>(
          mix32(row * 0x27d4eb2fu + column * 0x165667b1u) & 0x0f);
      const uint8_t hi = static_cast<uint8_t>(
          mix32(row * 0x27d4eb2fu + (column + 1) * 0x165667b1u) & 0x0f);
      problem.packed_w[row * (k / 2) + column / 2] =
          static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int block = 0; block < problem.blocks; ++block) {
      problem.w_scale[row * problem.blocks + block] =
          scales[(2 * row + 3 * block + 3) % scale_count];
    }
  }
  problem.reference = reference_w4a8(problem);
  return problem;
}

inline bool compare_output(const char* name, const std::vector<float>& actual,
                           const std::vector<float>& expected, int m, int n,
                           double rtol = 2.0e-4, double atol = 2.0e-4) {
  if (actual.size() != expected.size()) {
    std::cerr << "[FAIL] " << name << ": output size mismatch\n";
    return false;
  }
  int failures = 0;
  double max_abs = 0.0;
  double max_rel = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double diff = std::abs(static_cast<double>(actual[i]) - expected[i]);
    const double rel = diff / std::max(1.0e-30, std::abs(
                                                   static_cast<double>(expected[i])));
    max_abs = std::max(max_abs, diff);
    max_rel = std::max(max_rel, rel);
    if (!(diff <= atol + rtol * std::abs(static_cast<double>(expected[i])))) {
      if (failures < 5) {
        std::cerr << "[FAIL] " << name << " (m,n)=(" << i / n << ","
                  << i % n << ") actual=" << actual[i]
                  << " expected=" << expected[i] << " abs_diff=" << diff
                  << "\n";
      }
      ++failures;
    }
  }
  std::cout << (failures == 0 ? "[PASS] " : "[FAIL] ") << name
            << " mismatches=" << failures << "/" << actual.size()
            << " max_abs=" << max_abs << " max_rel=" << max_rel << "\n";
  (void)m;
  return failures == 0;
}

inline bool negative_control_discriminates(const Problem& problem) {
  const std::vector<float> wrong = reference_merged_k64_wrong(problem);
  int differing = 0;
  int reference_nonzero = 0;
  for (size_t i = 0; i < wrong.size(); ++i) {
    const double tolerance =
        2.0e-4 + 2.0e-4 * std::abs(static_cast<double>(problem.reference[i]));
    if (std::abs(static_cast<double>(problem.reference[i])) > tolerance) {
      ++reference_nonzero;
    }
    if (std::abs(static_cast<double>(wrong[i]) - problem.reference[i]) >
        tolerance) {
      ++differing;
    }
  }
  const bool pass = differing > 0 && reference_nonzero > 0;
  std::cout << (pass ? "[PASS] " : "[FAIL] ")
            << "merged_K64_negative_control differing_outputs=" << differing
            << "/" << wrong.size() << " reference_nonzero=" << reference_nonzero
            << "/" << wrong.size() << "\n";
  return pass;
}

inline void musa_check(musaError_t status, const char* expression) {
  if (status != musaSuccess) {
    std::ostringstream message;
    message << expression << " failed: " << musaGetErrorString(status);
    throw std::runtime_error(message.str());
  }
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t count) : count_(count) {
    musa_check(musaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)),
               "musaMalloc");
  }
  ~DeviceBuffer() { musaFree(pointer_); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* get() { return pointer_; }
  const T* get() const { return pointer_; }

  void upload(const std::vector<T>& source) {
    if (source.size() != count_) throw std::invalid_argument("upload size mismatch");
    musa_check(musaMemcpy(pointer_, source.data(), count_ * sizeof(T),
                          musaMemcpyHostToDevice),
               "musaMemcpyHostToDevice");
  }

  std::vector<T> download() const {
    std::vector<T> destination(count_);
    musa_check(musaMemcpy(destination.data(), pointer_, count_ * sizeof(T),
                          musaMemcpyDeviceToHost),
               "musaMemcpyDeviceToHost");
    return destination;
  }

 private:
  size_t count_;
  T* pointer_ = nullptr;
};

inline void synchronize(const char* kernel_name) {
  musa_check(musaGetLastError(), kernel_name);
  musa_check(musaDeviceSynchronize(), "musaDeviceSynchronize");
}

inline void select_logical_gpu0() {
  musa_check(musaSetDevice(0), "musaSetDevice(0)");
  int device = -1;
  musa_check(musaGetDevice(&device), "musaGetDevice");
  if (device != 0) throw std::runtime_error("selected device is not logical GPU0");
  const char* visible = std::getenv("MUSA_VISIBLE_DEVICES");
  std::cout << "LOGICAL_DEVICE=0 MUSA_VISIBLE_DEVICES="
            << (visible ? visible : "<unset>") << "\n";
}

}  // namespace k32
