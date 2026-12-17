// Weight formats of the GGUF file (CPU side) and the GPU "plane" repacking.
//
// CPU: experts kept on the CPU stay in their original GGUF block layout and
// are multiplied with AVX2 integer kernels against Q8_K-quantised activations.
//
// GPU: every quantised matrix is repacked losslessly (same quant values and
// scales, only rearranged) into separate, naturally aligned planes so that a
// lane can fetch one 32-weight unit with a few wide loads and feed dp4a.
#pragma once
#include <cstdint>
#include <cstddef>
#include "gguf.h"

#define QK_K 256

struct BlockQ8K {
    float d;
    int8_t qs[QK_K];
    int16_t bsums[QK_K / 16];
};

// Engine-internal CPU format: IQ3_XXS transcoded losslessly to 4-bit signed
// grid levels (one nibble per weight, value = LUT[nibble]) so that decoding is a
// single pshufb. Block of 256: fp16 d, 8 x uint8 (2*ls+1), 128 bytes nibbles.
#define GT_Q4L 200
#define Q4L_BLOCK_BYTES 138
void iq3_to_q4l(const void *src, void *dst, int64_t n);

// ---- CPU reference / kernels ----------------------------------------------
void dequant_row(uint32_t type, const void *src, float *dst, int64_t n);
void quantize_q8k(const float *x, BlockQ8K *y, int64_t n);
// dot of one quantised row (n weights) with Q8_K activations
float vec_dot(uint32_t type, const void *row, const BlockQ8K *y, int n);
float vec_dot_ref(uint32_t type, const void *row, const BlockQ8K *y, int n); // scalar reference
// two rows at once (same activation)
void vec_dot2(uint32_t type, const void *row0, const void *row1, const BlockQ8K *y, int n, float *out);

// ---- plane-layout matrices on the CPU ------------------------------------
// The CPU keeps its experts in exactly the GPU slot layout so that uploading
// an expert to the GPU cache is a plain DMA. These kernels compute the dot of
// row `row` of a plane-layout matrix (planes at base + off[i]) with Q8_K acts.
struct PlaneMat {
    uint32_t type;
    int rows, cols;
    const uint8_t *p[4];
};
float plane_dot(const PlaneMat &m, int row, const BlockQ8K *y);
void plane_dot2(const PlaneMat &m, int row, const BlockQ8K *y, float *out); // rows row, row+1
float plane_dot_ref(const PlaneMat &m, int row, const BlockQ8K *y);
void plane_dequant_row(const PlaneMat &m, int row, float *out);

// ---- GPU plane layout -----------------------------------------------------
// A matrix [rows][cols] in a GPU format occupies planes P0..P3 laid out back to
// back, each aligned to 256 bytes.
struct PlaneLayout {
    size_t off[4];
    size_t bytes; // total
};
PlaneLayout gpu_plane_layout(uint32_t type, int64_t rows, int64_t cols);
// Repack rows [0, rows) of a GGUF matrix into the plane buffer dst (host memory,
// gpu_plane_layout(...).bytes long).
void gpu_repack(uint32_t type, const uint8_t *src, int64_t rows, int64_t cols, uint8_t *dst);
