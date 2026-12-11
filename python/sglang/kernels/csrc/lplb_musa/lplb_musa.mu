#include <torch/library.h>
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <musa_runtime.h>

#include "torch_musa/csrc/core/MUSAStream.h"

#include <mutlass/fast_math.h>

namespace {

constexpr int kBlock = 256;

void check_musa(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_musa(), name, " must be a MUSA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

__global__ void prep_lp_inputs_kernel(
    const float* __restrict__ global_counts,
    const int64_t* __restrict__ log_single,
    const int64_t* __restrict__ log_replicated,
    const float* __restrict__ B1,
    const float* __restrict__ A_base_row_sum,
    float* __restrict__ A_full,
    float* __restrict__ b,
    float* __restrict__ t1,
    int num_logical,
    int num_gpus,
    int num_single,
    int num_red_log,
    int nc,
    int nv) {
  __shared__ float total;
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int i = 0; i < num_logical; ++i) {
      sum += global_counts[i];
    }
    total = mutlass::fast_max(sum, 1.0f);
  }
  __syncthreads();
  const float inv_total = 1.0f / total;
  for (int i = threadIdx.x; i < num_single; i += blockDim.x) {
    t1[i] = global_counts[log_single[i]] * inv_total;
  }
  for (int i = threadIdx.x; i < num_red_log; i += blockDim.x) {
    b[i] = global_counts[log_replicated[i]] * inv_total;
  }
  __syncthreads();
  for (int gpu = threadIdx.x; gpu < num_gpus; gpu += blockDim.x) {
    float acc = 0.0f;
    for (int k = 0; k < num_single; ++k) {
      acc += B1[gpu * num_single + k] * t1[k];
    }
    b[num_red_log + gpu] = -acc;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < nc; i += blockDim.x) {
    A_full[i * nv + (nv - 1)] = b[i] - A_base_row_sum[i];
  }
}

__device__ __forceinline__ float warp_reduce_sum(
    float value, float* reduce) {
  reduce[threadIdx.x] = value;
  __syncwarp();
  for (int stride = 16; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    }
    __syncwarp();
  }
  return reduce[0];
}

__global__ void ipm_kernel_dynamic(
    const float* __restrict__ A,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ result,
    int nc,
    int nv,
    int num_iters) {
  extern __shared__ float smem[];
  float* a = smem;
  float* ax2 = a + nc * nv;
  float* ax2a = ax2 + nc * nv;
  float* x = ax2a + nc * nc;
  float* ax2c = x + nv;
  float* r = ax2c + nc;
  float* d = r + nv;
  float* scalars = d + nv;  // alpha, d_max, max_residual, avail
  float* reduce = scalars + 4;

  for (int i = threadIdx.x; i < nc * nv; i += blockDim.x) {
    a[i] = A[i];
  }
  for (int j = threadIdx.x; j < nv; j += blockDim.x) {
    x[j] = 1.0f;
  }
  __syncthreads();

  for (int iter = 0; iter < num_iters; ++iter) {
    for (int i = threadIdx.x; i < nc * nv; i += blockDim.x) {
      ax2[i] = a[i] * x[i % nv] * x[i % nv];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < nc * nc; idx += blockDim.x) {
      const int i = idx / nc;
      const int j = idx - i * nc;
      float acc = 0.0f;
      for (int k = 0; k < nv; ++k) {
        acc += ax2[i * nv + k] * a[j * nv + k];
      }
      ax2a[idx] = acc;
    }
    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
      float acc = 0.0f;
      for (int k = 0; k < nv; ++k) {
        acc += ax2[i * nv + k] * c[k];
      }
      ax2c[i] = acc;
    }
    __syncthreads();

    // Block-parallel Cholesky of the KKT matrix (lower triangle).
    for (int k = 0; k < nc; ++k) {
      if (threadIdx.x == 0) {
        ax2a[k * nc + k] =
            sqrtf(mutlass::fast_max(ax2a[k * nc + k], 1e-12f));
      }
      __syncthreads();
      for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        if (i > k) {
          ax2a[i * nc + k] /= ax2a[k * nc + k];
        }
      }
      __syncthreads();
      for (int idx = threadIdx.x; idx < nc * nc; idx += blockDim.x) {
        const int i = idx / nc;
        const int j = idx - i * nc;
        if (j > k && i >= j) {
          ax2a[i * nc + j] -= ax2a[i * nc + k] * ax2a[j * nc + k];
        }
      }
      __syncthreads();
    }

    // Triangular solves: one warp is enough for these small matrices and
    // avoids a full block reduction per row.
    if (threadIdx.x < 32) {
      for (int i = 0; i < nc; ++i) {
        float partial = 0.0f;
        for (int j = threadIdx.x; j < i; j += 32) {
          partial += ax2a[i * nc + j] * ax2c[j];
        }
        const float sum = warp_reduce_sum(partial, reduce);
        if (threadIdx.x == 0) {
          ax2c[i] = (ax2c[i] - sum) / ax2a[i * nc + i];
        }
        __syncwarp();
      }
      for (int ii = nc - 1; ii >= 0; --ii) {
        float partial = 0.0f;
        for (int j = ii + 1 + threadIdx.x; j < nc; j += 32) {
          partial += ax2a[j * nc + ii] * ax2c[j];
        }
        const float sum = warp_reduce_sum(partial, reduce);
        if (threadIdx.x == 0) {
          ax2c[ii] = (ax2c[ii] - sum) / ax2a[ii * nc + ii];
        }
        __syncwarp();
      }
    }
    __syncthreads();

    for (int j = threadIdx.x; j < nv; j += blockDim.x) {
      float acc = 0.0f;
      for (int i = 0; i < nc; ++i) {
        acc += ax2c[i] * a[i * nv + j];
      }
      r[j] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float d_max = 0.0f;
      for (int j = 0; j < nv; ++j) {
        d[j] = x[j] * (c[j] - r[j]);
        d_max = mutlass::fast_max(d_max, d[j]);
      }
      const float alpha = d_max > 1e-9f ? 0.999f / d_max : 1.0f;
      for (int j = 0; j < nv; ++j) {
        x[j] *= 1.0f - alpha * d[j];
      }
      scalars[0] = alpha;
      scalars[1] = d_max;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float max_residual = 0.0f;
    for (int i = 0; i < nc; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < nv; ++j) {
        acc += a[i * nv + j] * x[j];
      }
      max_residual = mutlass::fast_max(max_residual, fabsf(acc - b[i]));
    }
    const float d_max = scalars[1];
    const bool avail = (d_max < 0.1f) && (x[nv - 1] >= 0.0f) &&
                       (x[nv - 1] < 1e-4f) && (max_residual < 0.05f);
    scalars[2] = max_residual;
    scalars[3] = avail ? 1.0f : 0.0f;
  }
  __syncthreads();
  const bool avail = scalars[3] != 0.0f;
  for (int j = threadIdx.x; j < nv; j += blockDim.x) {
    result[j] = avail ? x[j] : 0.5f;
  }
}

template <int NC, int NV>
__global__ void ipm_kernel_t(
    const float* __restrict__ A,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ result,
    int num_iters) {
  const int nc = NC;
  const int nv = NV;
  extern __shared__ float smem[];
  float* a = smem;
  float* ax2 = a + nc * nv;
  float* ax2a = ax2 + nc * nv;
  float* x = ax2a + nc * nc;
  float* ax2c = x + nv;
  float* r = ax2c + nc;
  float* d = r + nv;
  float* scalars = d + nv;  // alpha, d_max, max_residual, avail
  float* reduce = scalars + 4;

  for (int i = threadIdx.x; i < nc * nv; i += blockDim.x) {
    a[i] = A[i];
  }
  for (int j = threadIdx.x; j < nv; j += blockDim.x) {
    x[j] = 1.0f;
  }
  __syncthreads();

  for (int iter = 0; iter < num_iters; ++iter) {
    for (int i = threadIdx.x; i < nc * nv; i += blockDim.x) {
      ax2[i] = a[i] * x[i % nv] * x[i % nv];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < nc * nc; idx += blockDim.x) {
      const int i = idx / nc;
      const int j = idx - i * nc;
      float acc = 0.0f;
      for (int k = 0; k < nv; ++k) {
        acc += ax2[i * nv + k] * a[j * nv + k];
      }
      ax2a[idx] = acc;
    }
    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
      float acc = 0.0f;
      for (int k = 0; k < nv; ++k) {
        acc += ax2[i * nv + k] * c[k];
      }
      ax2c[i] = acc;
    }
    __syncthreads();

    // Block-parallel Cholesky of the KKT matrix (lower triangle).
    for (int k = 0; k < nc; ++k) {
      if (threadIdx.x == 0) {
        ax2a[k * nc + k] =
            sqrtf(mutlass::fast_max(ax2a[k * nc + k], 1e-12f));
      }
      __syncthreads();
      for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        if (i > k) {
          ax2a[i * nc + k] /= ax2a[k * nc + k];
        }
      }
      __syncthreads();
      for (int idx = threadIdx.x; idx < nc * nc; idx += blockDim.x) {
        const int i = idx / nc;
        const int j = idx - i * nc;
        if (j > k && i >= j) {
          ax2a[i * nc + j] -= ax2a[i * nc + k] * ax2a[j * nc + k];
        }
      }
      __syncthreads();
    }

    // Triangular solves: one warp is enough for these small matrices and
    // avoids a full block reduction per row.
    if (threadIdx.x < 32) {
      for (int i = 0; i < nc; ++i) {
        float partial = 0.0f;
        for (int j = threadIdx.x; j < i; j += 32) {
          partial += ax2a[i * nc + j] * ax2c[j];
        }
        const float sum = warp_reduce_sum(partial, reduce);
        if (threadIdx.x == 0) {
          ax2c[i] = (ax2c[i] - sum) / ax2a[i * nc + i];
        }
        __syncwarp();
      }
      for (int ii = nc - 1; ii >= 0; --ii) {
        float partial = 0.0f;
        for (int j = ii + 1 + threadIdx.x; j < nc; j += 32) {
          partial += ax2a[j * nc + ii] * ax2c[j];
        }
        const float sum = warp_reduce_sum(partial, reduce);
        if (threadIdx.x == 0) {
          ax2c[ii] = (ax2c[ii] - sum) / ax2a[ii * nc + ii];
        }
        __syncwarp();
      }
    }
    __syncthreads();

    for (int j = threadIdx.x; j < nv; j += blockDim.x) {
      float acc = 0.0f;
      for (int i = 0; i < nc; ++i) {
        acc += ax2c[i] * a[i * nv + j];
      }
      r[j] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float d_max = 0.0f;
      for (int j = 0; j < nv; ++j) {
        d[j] = x[j] * (c[j] - r[j]);
        d_max = mutlass::fast_max(d_max, d[j]);
      }
      const float alpha = d_max > 1e-9f ? 0.999f / d_max : 1.0f;
      for (int j = 0; j < nv; ++j) {
        x[j] *= 1.0f - alpha * d[j];
      }
      scalars[0] = alpha;
      scalars[1] = d_max;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float max_residual = 0.0f;
    for (int i = 0; i < nc; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < nv; ++j) {
        acc += a[i * nv + j] * x[j];
      }
      max_residual = mutlass::fast_max(max_residual, fabsf(acc - b[i]));
    }
    const float d_max = scalars[1];
    const bool avail = (d_max < 0.1f) && (x[nv - 1] >= 0.0f) &&
                       (x[nv - 1] < 1e-4f) && (max_residual < 0.05f);
    scalars[2] = max_residual;
    scalars[3] = avail ? 1.0f : 0.0f;
  }
  __syncthreads();
  const bool avail = scalars[3] != 0.0f;
  for (int j = threadIdx.x; j < nv; j += blockDim.x) {
    result[j] = avail ? x[j] : 0.5f;
  }
}

__global__ void post_kernel(
    const float* __restrict__ x,
    const float* __restrict__ t1,
    const int64_t* __restrict__ phy_single,
    const int64_t* __restrict__ phy_replicated,
    const int32_t* __restrict__ log2phy,
    float* __restrict__ phy_prob,
    float* __restrict__ log2phy_prob,
    int num_logical,
    int max_copies,
    int num_single,
    int num_red_phy) {
  const int phy_prob_size = num_single + num_red_phy + 1;
  const int invalid_slot = num_single + num_red_phy;
  for (int i = threadIdx.x; i < phy_prob_size; i += blockDim.x) {
    phy_prob[i] = 0.0f;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < num_red_phy; i += blockDim.x) {
    phy_prob[phy_replicated[i]] = mutlass::fast_max(x[i], 0.0f);
  }
  for (int i = threadIdx.x; i < num_single; i += blockDim.x) {
    phy_prob[phy_single[i]] = t1[i];
  }
  __syncthreads();
  const int total = num_logical * max_copies;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const int physical = log2phy[idx];
    const int safe = physical < 0 ? invalid_slot : physical;
    log2phy_prob[idx] = phy_prob[safe];
  }
}

__global__ void dispatch_probability_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ log2phy_prob,
    const int32_t* __restrict__ log2phy_map,
    const float* __restrict__ random_vals,
    int32_t* __restrict__ out,
    int n,
    int max_copies) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const int logical = topk_ids[i];
  const float* prob_row = log2phy_prob + logical * max_copies;
  const int32_t* map_row = log2phy_map + logical * max_copies;

  float row_sum = 0.0f;
  for (int j = 0; j < max_copies; ++j) {
    row_sum += prob_row[j];
  }
  const bool use_fallback = row_sum <= 0.0f;
  if (use_fallback) {
    row_sum = 0.0f;
    for (int j = 0; j < max_copies; ++j) {
      if (map_row[j] >= 0) {
        row_sum += 1.0f;
      }
    }
  }
  const float u = random_vals[i] * row_sum;
  float cum = 0.0f;
  int chosen = max_copies - 1;
  bool found = false;
  for (int j = 0; j < max_copies; ++j) {
    const float p = use_fallback ? (map_row[j] >= 0 ? 1.0f : 0.0f)
                                 : prob_row[j];
    cum += p;
    if (!found && cum > u) {
      chosen = j;
      found = true;
    }
  }
  out[i] = map_row[chosen];
}

void prep_lp_inputs(
    const at::Tensor& global_counts,
    const at::Tensor& log_single,
    const at::Tensor& log_replicated,
    const at::Tensor& B1,
    const at::Tensor& A_base_row_sum,
    at::Tensor A_full,
    at::Tensor b,
    at::Tensor t1) {
  check_musa(global_counts, "global_counts");
  check_musa(log_single, "log_single");
  check_musa(log_replicated, "log_replicated");
  check_musa(B1, "B1");
  check_musa(A_base_row_sum, "A_base_row_sum");
  check_musa(A_full, "A_full");
  check_musa(b, "b");
  check_musa(t1, "t1");
  TORCH_CHECK(global_counts.scalar_type() == at::kFloat, "counts must be fp32");
  TORCH_CHECK(log_single.scalar_type() == at::kLong, "log_single must be int64");
  TORCH_CHECK(
      log_replicated.scalar_type() == at::kLong,
      "log_replicated must be int64");
  TORCH_CHECK(B1.scalar_type() == at::kFloat, "B1 must be fp32");
  TORCH_CHECK(
      A_base_row_sum.scalar_type() == at::kFloat,
      "A_base_row_sum must be fp32");
  TORCH_CHECK(A_full.scalar_type() == at::kFloat, "A_full must be fp32");
  TORCH_CHECK(b.scalar_type() == at::kFloat, "b must be fp32");
  TORCH_CHECK(t1.scalar_type() == at::kFloat, "t1 must be fp32");
  const int num_logical = static_cast<int>(global_counts.numel());
  const int num_gpus = static_cast<int>(B1.size(0));
  const int num_single = static_cast<int>(B1.size(1));
  const int num_red_log = static_cast<int>(log_replicated.numel());
  const int nc = static_cast<int>(A_full.size(0));
  const int nv = static_cast<int>(A_full.size(1));
  TORCH_CHECK(nc == num_red_log + num_gpus, "A_full rows mismatch");
  TORCH_CHECK(A_base_row_sum.numel() == nc, "row-sum shape mismatch");
  TORCH_CHECK(b.numel() == nc && t1.numel() == num_single, "vector mismatch");
  TORCH_CHECK(
      log_single.numel() == num_single, "log_single shape mismatch");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  prep_lp_inputs_kernel<<<1, kBlock, 0, stream>>>(
      global_counts.data_ptr<float>(),
      log_single.data_ptr<int64_t>(),
      log_replicated.data_ptr<int64_t>(),
      B1.data_ptr<float>(),
      A_base_row_sum.data_ptr<float>(),
      A_full.data_ptr<float>(),
      b.data_ptr<float>(),
      t1.data_ptr<float>(),
      num_logical,
      num_gpus,
      num_single,
      num_red_log,
      nc,
      nv);
}

at::Tensor solve_ipm(
    const at::Tensor& A,
    const at::Tensor& b,
    const at::Tensor& c,
    int64_t num_iters) {
  check_musa(A, "A");
  check_musa(b, "b");
  check_musa(c, "c");
  TORCH_CHECK(A.scalar_type() == at::kFloat, "A must be fp32");
  TORCH_CHECK(b.scalar_type() == at::kFloat, "b must be fp32");
  TORCH_CHECK(c.scalar_type() == at::kFloat, "c must be fp32");
  TORCH_CHECK(A.dim() == 2, "A must be [NC, NV]");
  const int nc = static_cast<int>(A.size(0));
  const int nv = static_cast<int>(A.size(1));
  TORCH_CHECK(b.numel() == nc && c.numel() == nv, "vector shape mismatch");
  auto result = at::empty({nv}, A.options());
  const size_t shared_bytes =
      static_cast<size_t>(2 * nc * nv + nc * nc + nc + 3 * nv + 4 + kBlock) *
      sizeof(float);
  TORCH_CHECK(shared_bytes <= 64 * 1024, "LPLB IPM shared memory too large");
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  const int iters = static_cast<int>(num_iters);
  const float* a_ptr = A.data_ptr<float>();
  const float* b_ptr = b.data_ptr<float>();
  const float* c_ptr = c.data_ptr<float>();
  float* result_ptr = result.data_ptr<float>();
#define LPLB_IPM_CASE(NC)                                                     \
  case NC * 1000 + (NC + 18):                                                 \
    ipm_kernel_t<NC, NC + 18><<<1, kBlock, shared_bytes, stream>>>(           \
        a_ptr, b_ptr, c_ptr, result_ptr, iters);                             \
    break;
  switch (nc * 1000 + nv) {
    LPLB_IPM_CASE(22)
    LPLB_IPM_CASE(23)
    LPLB_IPM_CASE(24)
    LPLB_IPM_CASE(25)
    LPLB_IPM_CASE(26)
    LPLB_IPM_CASE(27)
    LPLB_IPM_CASE(28)
    LPLB_IPM_CASE(29)
    LPLB_IPM_CASE(30)
    LPLB_IPM_CASE(31)
    LPLB_IPM_CASE(32)
    default:
      ipm_kernel_dynamic<<<1, kBlock, shared_bytes, stream>>>(
          a_ptr, b_ptr, c_ptr, result_ptr, nc, nv, iters);
      break;
  }
#undef LPLB_IPM_CASE
  return result;
}

void extract_log2phy_prob(
    const at::Tensor& x,
    const at::Tensor& t1,
    const at::Tensor& phy_single,
    const at::Tensor& phy_replicated,
    const at::Tensor& log2phy,
    at::Tensor phy_prob,
    at::Tensor log2phy_prob) {
  check_musa(x, "x");
  check_musa(t1, "t1");
  check_musa(phy_single, "phy_single");
  check_musa(phy_replicated, "phy_replicated");
  check_musa(log2phy, "log2phy");
  check_musa(phy_prob, "phy_prob");
  check_musa(log2phy_prob, "log2phy_prob");
  TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be fp32");
  TORCH_CHECK(t1.scalar_type() == at::kFloat, "t1 must be fp32");
  TORCH_CHECK(
      phy_single.scalar_type() == at::kLong, "phy_single must be int64");
  TORCH_CHECK(
      phy_replicated.scalar_type() == at::kLong,
      "phy_replicated must be int64");
  TORCH_CHECK(log2phy.scalar_type() == at::kInt, "log2phy must be int32");
  TORCH_CHECK(phy_prob.scalar_type() == at::kFloat, "phy_prob must be fp32");
  TORCH_CHECK(
      log2phy_prob.scalar_type() == at::kFloat,
      "log2phy_prob must be fp32");
  TORCH_CHECK(log2phy.dim() == 2, "log2phy must be [logical, copies]");
  const int num_logical = static_cast<int>(log2phy.size(0));
  const int max_copies = static_cast<int>(log2phy.size(1));
  const int num_single = static_cast<int>(phy_single.numel());
  const int num_red_phy = static_cast<int>(phy_replicated.numel());
  TORCH_CHECK(
      log2phy_prob.sizes() == log2phy.sizes(), "output shape mismatch");
  TORCH_CHECK(
      phy_prob.numel() == num_single + num_red_phy + 1,
      "workspace shape mismatch");
  TORCH_CHECK(
      t1.numel() == num_single && x.numel() >= num_red_phy,
      "input shape mismatch");

  musaStream_t stream = at::musa::getCurrentMUSAStream();
  post_kernel<<<1, kBlock, 0, stream>>>(
      x.data_ptr<float>(),
      t1.data_ptr<float>(),
      phy_single.data_ptr<int64_t>(),
      phy_replicated.data_ptr<int64_t>(),
      log2phy.data_ptr<int32_t>(),
      phy_prob.data_ptr<float>(),
      log2phy_prob.data_ptr<float>(),
      num_logical,
      max_copies,
      num_single,
      num_red_phy);
}

at::Tensor dispatch_probability(
    const at::Tensor& topk_ids,
    const at::Tensor& log2phy_prob,
    const at::Tensor& log2phy_map,
    const at::Tensor& random_vals) {
  check_musa(topk_ids, "topk_ids");
  check_musa(log2phy_prob, "log2phy_prob");
  check_musa(log2phy_map, "log2phy_map");
  check_musa(random_vals, "random_vals");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "topk_ids must be int32");
  TORCH_CHECK(
      log2phy_prob.scalar_type() == at::kFloat,
      "log2phy_prob must be fp32");
  TORCH_CHECK(
      log2phy_map.scalar_type() == at::kInt, "log2phy_map must be int32");
  TORCH_CHECK(
      random_vals.scalar_type() == at::kFloat, "random_vals must be fp32");
  TORCH_CHECK(log2phy_prob.dim() == 2, "log2phy_prob must be 2-D");
  TORCH_CHECK(
      log2phy_prob.sizes() == log2phy_map.sizes(),
      "log2phy map/probability shape mismatch");
  const int n = static_cast<int>(topk_ids.numel());
  const int max_copies = static_cast<int>(log2phy_prob.size(1));
  TORCH_CHECK(
      random_vals.numel() == n, "random_vals shape mismatch");
  auto out = at::empty({n}, topk_ids.options());
  if (n == 0) {
    return out;
  }
  const int grid = mutlass::ceil_div(n, kBlock);
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  dispatch_probability_kernel<<<grid, kBlock, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      log2phy_prob.data_ptr<float>(),
      log2phy_map.data_ptr<int32_t>(),
      random_vals.data_ptr<float>(),
      out.data_ptr<int32_t>(),
      n,
      max_copies);
  return out;
}

}  // namespace

TORCH_LIBRARY(lplb_musa, m) {
  m.def(
      "prep_lp_inputs(Tensor global_counts, Tensor log_single, "
      "Tensor log_replicated, Tensor B1, Tensor A_base_row_sum, "
      "Tensor(a!) A_full, Tensor(b!) b, Tensor(c!) t1) -> ()");
  m.impl("prep_lp_inputs", torch::kMUSA, &prep_lp_inputs);
  m.def(
      "solve_ipm(Tensor A, Tensor b, Tensor c, int num_iters) -> Tensor");
  m.impl("solve_ipm", torch::kMUSA, &solve_ipm);
  m.def(
      "extract_log2phy_prob(Tensor x, Tensor t1, Tensor phy_single, "
      "Tensor phy_replicated, Tensor log2phy, Tensor(a!) phy_prob, "
      "Tensor(b!) log2phy_prob) -> ()");
  m.impl("extract_log2phy_prob", torch::kMUSA, &extract_log2phy_prob);
  m.def(
      "dispatch_probability(Tensor topk_ids, Tensor log2phy_prob, "
      "Tensor log2phy_map, Tensor random_vals) -> Tensor");
  m.impl("dispatch_probability", torch::kMUSA, &dispatch_probability);
}