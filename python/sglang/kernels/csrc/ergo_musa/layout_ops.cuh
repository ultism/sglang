#pragma once

// Device-side route layout, task construction, and route gather/scatter for
// the Ergo W4A8 expert path. All launches are stream-ordered and allocation
// free, so the sequence is graph-capture safe. Shapes that determine the
// launch grid (tokens, top_k, max_m_tiles) must be fixed for a captured graph.

#include <musa_runtime.h>

#include <cstdint>

namespace ergo_musa {

__global__ void zero_int_kernel(int* values, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) values[index] = 0;
}

__global__ void route_count_kernel(
    const int* topk_ids, int routes, int num_experts, int* counts) {
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const int expert = topk_ids[route];
  if (expert >= 0 && expert < num_experts) {
    atomicAdd(counts + expert, 1);
  }
}

__global__ void route_scan_kernel(
    const int* counts,
    int num_experts,
    int* padded,
    int* input_offsets,
    int* output_offsets,
    int* total_padded,
    int* route_counter) {
  __shared__ int scan[256];
  const int expert = threadIdx.x;
  if (expert < num_experts) {
    const int count = counts[expert];
    scan[expert] = count;
    padded[expert] = ((count + 15) >> 4) << 4;
    route_counter[expert] = 0;
  }
  __syncthreads();
  if (expert == 0) {
    int input = 0;
    int output = 0;
    for (int index = 0; index < num_experts; ++index) {
      input_offsets[index] = input;
      output_offsets[index] = output;
      input += scan[index];
      output += ((scan[index] + 15) >> 4) << 4;
    }
    total_padded[0] = output;
  }
}

__global__ void invalidate_routes_kernel(int* route_rows, int routes) {
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route < routes) route_rows[route] = -1;
}

__global__ void route_rows_kernel(
    const int* topk_ids,
    int routes,
    int num_experts,
    int* route_counter,
    int* route_rows) {
  const int expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= num_experts) return;
  // Deterministic token-major row assignment. Atomics make the row order
  // depend on scheduling, which breaks graph replay and cross-call checks.
  int row = 0;
  for (int route = 0; route < routes; ++route) {
    if (topk_ids[route] == expert) {
      route_rows[route] = row++;
    }
  }
}

__global__ void build_tasks_kernel(
    const int* counts,
    int num_experts,
    int max_m_tiles,
    int n_tiles,
    int* tasks) {
  const int per_expert = max_m_tiles * n_tiles;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= num_experts * per_expert) return;
  const int expert = index / per_expert;
  const int remainder = index - expert * per_expert;
  const int m_tile = remainder / n_tiles;
  const int n_tile = remainder - m_tile * n_tiles;
  const int valid_m_tiles = (counts[expert] + 15) >> 4;
  int* task = tasks + index * 3;
  if (m_tile < valid_m_tiles) {
    task[0] = expert;
    task[1] = m_tile;
    task[2] = n_tile;
  } else {
    task[0] = -1;
    task[1] = 0;
    task[2] = 0;
  }
}

__global__ void scatter_rows_kernel(
    const float* hidden,
    const int* topk_ids,
    const int* route_rows,
    const int* output_offsets,
    float* output,
    int routes,
    int topk,
    int hidden_size) {
  const int route = blockIdx.x;
  if (route >= routes) return;
  const int expert = topk_ids[route];
  const int row = route_rows[route];
  if (expert < 0 || row < 0) return;
  const int token = route / topk;
  const float* source = hidden + static_cast<size_t>(token) * hidden_size;
  float* destination =
      output + static_cast<size_t>(output_offsets[expert] + row) * hidden_size;
  for (int column = threadIdx.x; column < hidden_size; column += blockDim.x) {
    destination[column] = source[column];
  }
}

__global__ void gather_routes_kernel(
    const float* expert_output,
    const int* topk_ids,
    const int* route_rows,
    const int* output_offsets,
    float* route_output,
    int routes,
    int topk,
    int hidden_size) {
  const int route = blockIdx.x;
  if (route >= routes) return;
  const int expert = topk_ids[route];
  const int row = route_rows[route];
  float* destination = route_output + static_cast<size_t>(route) * hidden_size;
  if (expert < 0 || row < 0) {
    for (int column = threadIdx.x; column < hidden_size; column += blockDim.x) {
      destination[column] = 0.0f;
    }
    return;
  }
  const float* source =
      expert_output + static_cast<size_t>(output_offsets[expert] + row) * hidden_size;
  for (int column = threadIdx.x; column < hidden_size; column += blockDim.x) {
    destination[column] = source[column];
  }
}

inline void route_layout_launch(
    const int* topk_ids,
    int tokens,
    int topk,
    int num_experts,
    int max_m_tiles,
    int n_tiles,
    int* counts,
    int* padded,
    int* input_offsets,
    int* output_offsets,
    int* route_rows,
    int* tasks,
    int* total_padded,
    int* route_counter,
    musaStream_t stream) {
  const int routes = tokens * topk;
  zero_int_kernel<<<(num_experts + 255) / 256, 256, 0, stream>>>(
      counts, num_experts);
  route_count_kernel<<<(routes + 255) / 256, 256, 0, stream>>>(
      topk_ids, routes, num_experts, counts);
  route_scan_kernel<<<1, 256, 0, stream>>>(
      counts, num_experts, padded, input_offsets, output_offsets, total_padded,
      route_counter);
  invalidate_routes_kernel<<<(routes + 255) / 256, 256, 0, stream>>>(
      route_rows, routes);
  route_rows_kernel<<<(num_experts + 255) / 256, 256, 0, stream>>>(
      topk_ids, routes, num_experts, route_counter, route_rows);
  const int task_count = num_experts * max_m_tiles * n_tiles;
  build_tasks_kernel<<<(task_count + 255) / 256, 256, 0, stream>>>(
      counts, num_experts, max_m_tiles, n_tiles, tasks);
}

inline void build_tasks_launch(
    const int* counts,
    int num_experts,
    int max_m_tiles,
    int n_tiles,
    int* tasks,
    musaStream_t stream) {
  const int task_count = num_experts * max_m_tiles * n_tiles;
  build_tasks_kernel<<<(task_count + 255) / 256, 256, 0, stream>>>(
      counts, num_experts, max_m_tiles, n_tiles, tasks);
}

inline void scatter_rows_launch(
    const float* hidden,
    const int* topk_ids,
    const int* route_rows,
    const int* output_offsets,
    float* output,
    int routes,
    int topk,
    int hidden_size,
    musaStream_t stream) {
  scatter_rows_kernel<<<routes, 256, 0, stream>>>(
      hidden, topk_ids, route_rows, output_offsets, output, routes, topk,
      hidden_size);
}

inline void gather_routes_launch(
    const float* expert_output,
    const int* topk_ids,
    const int* route_rows,
    const int* output_offsets,
    float* route_output,
    int routes,
    int topk,
    int hidden_size,
    musaStream_t stream) {
  gather_routes_kernel<<<routes, 256, 0, stream>>>(
      expert_output, topk_ids, route_rows, output_offsets, route_output,
      routes, topk, hidden_size);
}

}  // namespace ergo_musa