// Optional Vulkan compute offload to the integrated GPU (Intel HD 520 on the
// target laptop). The model mapping is imported zero-copy, so CPU and GPU read
// the same weights. Used for the dense Q4 mat-vecs of multi-token passes.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct ik_gpu ik_gpu;

// Import the given tensors (offset, size inside map) for GPU use. Returns NULL
// if no usable GPU (or the import fails).
ik_gpu *ik_gpu_create(const uint8_t *map, size_t map_size, const uint64_t *tensor_off, const uint64_t *tensor_size,
                      int n_tensors, int verbose);
void ik_gpu_destroy(ik_gpu *g);

// Batched Q4 mat-vec: begin with the activations shared by all items
// (x: [ny][cols] floats), add items, run (submits and waits), then read results.
int ik_gpu_begin(ik_gpu *g, const float *x, int ny, int cols);
// Queue y[j][r] = dot(row r of W, x[j]); returns a handle for ik_gpu_result.
int ik_gpu_add_q4(ik_gpu *g, const uint8_t *w, int rows, size_t row_bytes);
void ik_gpu_run(ik_gpu *g);
// Pointer to results of item h: [ny][rows] with row stride = rows.
const float *ik_gpu_result(ik_gpu *g, int h);
