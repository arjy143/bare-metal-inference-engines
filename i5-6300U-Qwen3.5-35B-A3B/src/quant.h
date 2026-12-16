// Quantisation formats and dot-product kernels.
//
// All quantised weight formats use 256-element super-blocks along the input
// (reduction) dimension. Activations are quantised on the fly to Q8K
// (int8 + one float scale per 256 + int16 sums per 32) so that every weight
// format can be multiplied with integer SIMD (vpmaddubsw / vpmaddwd).
//
//  type  bytes/256  bits/weight   layout
//  Q8    272        8.50          fp16 scale per 32, int8 symmetric
//  Q4    136        4.25          row f32 d,dmin; u8 scale+u8 min per 64; 4-bit q
//  Q3    104        3.25          row f32 d,dmin; u8 scale+u8 min per 64; 3-bit q
//  Q2     72        2.25          row f32 d,dmin; u8 scale+u8 min per 64; 2-bit q
//
// Dequantised weight = d_row * scale_g * q - dmin_row * min_g  (asymmetric).
#pragma once
#include "common.h"

#define QK 256

enum ik_type {
    IK_F32 = 0,
    IK_F16 = 1,
    IK_Q8 = 2,
    IK_Q4 = 3,
    IK_Q3 = 4,
    IK_Q2 = 5,
    IK_BF16 = 6, // only used as an input type by the converter
    IK_TYPE_COUNT
};

typedef struct {
    uint16_t d[8];
    int8_t qs[QK];
} blk_q8;

// Q4/Q3/Q2 rows start with an 8-byte header {float d, float dmin} followed by
// super-blocks. Each super-block has 4 groups of 64 weights with 8-bit scale
// and min relative to the row header:  w = d*sc[g]*q - dmin*mn[g].
#define IK_ROW_HDR 8

typedef struct {
    uint8_t sc[4];
    uint8_t mn[4];
    uint8_t qs[QK / 2]; // chunk c (32 B): low nibble = w[64c+i], high = w[64c+32+i]
} blk_q4;

// Q2/Q3 chunk c (32 B) covers w[128c .. 128c+127]; byte i holds
//   bits 0-1: w[128c+i]   bits 4-5: w[128c+32+i]   (group 2c)
//   bits 2-3: w[128c+64+i] bits 6-7: w[128c+96+i]  (group 2c+1)
// so slices are extracted with masks (x1 / x4) and one shift.
typedef struct {
    uint8_t sc[4];
    uint8_t mn[4];
    uint8_t qs[QK / 4];
} blk_q2;

typedef struct {
    uint8_t sc[4];
    uint8_t mn[4];
    uint8_t ql[QK / 4]; // low two bits, layout as Q2
    uint8_t qh[QK / 8]; // bit (4c+s) of byte i = high bit of w[128c+32s+i]
} blk_q3;

// Activation block (one per 256 values). Values = D * k * qs, with D shared by
// the whole vector and k in [1,16] per block, so integer kernels can fold k
// into the vpmaddwd scale operand and accumulate a whole row in int32.
typedef struct {
    int8_t qs[QK];
    int16_t x[8];   // {0,0,0,0, s0,s1,s2,s3}: sums of qs over each 64-group
    float bf[4];    // D*k*s_g
    float d;        // D*k
    float D;
    int16_t k;
    int16_t pad[3];
    int32_t pad2[4];
} blk_q8k;

_Static_assert(sizeof(blk_q8) == 272, "q8");
_Static_assert(sizeof(blk_q4) == 136, "q4");
_Static_assert(sizeof(blk_q3) == 104, "q3");
_Static_assert(sizeof(blk_q2) == 72, "q2");
_Static_assert(sizeof(blk_q8k) == 320, "q8k");

const char *ik_type_name(int type);
int ik_type_from_name(const char *name); // -1 if unknown
// Bytes needed to store one row of n elements.
size_t ik_row_size(int type, int64_t n);
int ik_type_is_quant(int type);

// Weight quantisers (used by the converter). n must be a multiple of QK.
void ik_quantize_row(int type, const float *x, void *dst, int64_t n);
void ik_dequantize_row(int type, const void *src, float *y, int64_t n);

// Activation quantiser. n must be a multiple of QK.
void ik_quantize_q8k(const float *x, blk_q8k *y, int64_t n);

// Dot products of one weight row (nb super-blocks, or n floats for F32/F16)
// with ny (1..4) activation rows. out[j] = dot(w, y[j]).
typedef void (*ik_vec_dot_fn)(int n, const void *w, const void *const *y, int ny, float *out);
ik_vec_dot_fn ik_get_vec_dot(int type);

// Multi-row kernel: out[r*ldo + j] = dot(row r, y[j]) for r < nr, j < ny
// (rows are ldw bytes apart; any nr >= 1, ny >= 1).
typedef void (*ik_gemm_fn)(int n, const void *w, size_t ldw, int nr, const void *const *y, int ny, float *out,
                           size_t ldo);
ik_gemm_fn ik_get_gemm(int type);

// Scalar reference (for tests): dot of dequantised row with dequantised q8k.
float ik_ref_dot(int type, const void *w, const blk_q8k *y, int64_t n);
