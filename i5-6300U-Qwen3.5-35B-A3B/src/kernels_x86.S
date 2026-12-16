// Hand-scheduled AVX2 kernels (GNU as, Intel syntax, System V ABI).
//
// ik_gemv2_q4_asm / ik_gemv2_q2_asm: two weight rows x one activation vector,
// integer-folded exactly like gemv2_impl in quant.c (same int16 scale products,
// same int32 accumulation order per lane, same flush points), so results are
// bit-identical. The float tail (finish_row) stays in C.
//
//   void ik_gemv2_q4_asm(const uint8_t *b0, const uint8_t *b1, const void *y,
//                        long nb, float *acc);
//   rdi = first super-block of row 0 (after the row header)
//   rsi = first super-block of row 1
//   rdx = activation blocks (blk_q8k, 320 bytes)
//   rcx = number of super-blocks
//   r8  = output: accf0[8] accf1[8] accmf0[4] accmf1[4]
//
// blk_q8k layout: qs[256] @0, x[8] (int16) @256, ..., k (int16) @296.

    .intel_syntax noprefix
    .section .rodata
    .p2align 5
shuf_g0: .byte 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1
shuf_g1: .byte 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3
shuf_g2: .byte 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5
shuf_g3: .byte 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7
mask_0f: .fill 32, 1, 0x0f
mask_03: .fill 32, 1, 0x03
mask_0c: .fill 32, 1, 0x0c
mul4_q2: .short 4,1,4,1,1,1,1,1

    .text

// ---------------------------------------------------------------------------
// Q4: 136-byte super-blocks: sc[4] mn[4] qs[128]
// registers:
//   ymm15 = 0x0f mask          ymm14/ymm13 = int32 acc row0/row1
//   xmm12/xmm11 = int32 mins acc row0/row1
//   ymm10/ymm9 = float acc row0/row1   xmm8/xmm7 = float mins acc row0/row1
//   ymm0/ymm1 = scale vectors row0/row1, ymm2-ymm6 temporaries
// ---------------------------------------------------------------------------
.macro Q4_CHUNK c
    vmovdqu     ymm2, [rdi + 8 + 32*\c]
    vmovdqu     ymm3, [rsi + 8 + 32*\c]
    vpsrlw      ymm4, ymm2, 4
    vpsrlw      ymm5, ymm3, 4
    vpand       ymm2, ymm2, ymm15
    vpand       ymm3, ymm3, ymm15
    vpand       ymm4, ymm4, ymm15
    vpand       ymm5, ymm5, ymm15
    vpmaddubsw  ymm2, ymm2, [rdx + 64*\c]
    vpmaddubsw  ymm3, ymm3, [rdx + 64*\c]
    vpmaddubsw  ymm4, ymm4, [rdx + 64*\c + 32]
    vpmaddubsw  ymm5, ymm5, [rdx + 64*\c + 32]
    vpaddw      ymm2, ymm2, ymm4
    vpaddw      ymm3, ymm3, ymm5
    vpshufb     ymm4, ymm0, [rip + shuf_g\c]
    vpshufb     ymm5, ymm1, [rip + shuf_g\c]
    vpmaddwd    ymm2, ymm2, ymm4
    vpmaddwd    ymm3, ymm3, ymm5
    vpaddd      ymm14, ymm14, ymm2
    vpaddd      ymm13, ymm13, ymm3
.endm

// per-super-block scale setup shared by Q4 and Q2 (\q2 = 1 applies the x4)
.macro SCALES q2
    vpbroadcastw xmm6, word ptr [rdx + 296]       // k
    vpmovzxbw   xmm0, qword ptr [rdi]               // row0 sc[4] mn[4]
    vpmovzxbw   xmm1, qword ptr [rsi]
    vpmullw     xmm0, xmm0, xmm6
    vpmullw     xmm1, xmm1, xmm6
    vmovdqa     xmm6, [rdx + 256]                   // x: {0,0,0,0,s0..s3}
    vpmaddwd    xmm4, xmm0, xmm6
    vpmaddwd    xmm5, xmm1, xmm6
    vpaddd      xmm12, xmm12, xmm4
    vpaddd      xmm11, xmm11, xmm5
.if \q2
    vmovdqa     xmm6, [rip + mul4_q2]
    vpmullw     xmm0, xmm0, xmm6
    vpmullw     xmm1, xmm1, xmm6
.endif
    vinserti128 ymm0, ymm0, xmm0, 1
    vinserti128 ymm1, ymm1, xmm1, 1
.endm

.macro FLUSH
    vcvtdq2ps   ymm2, ymm14
    vcvtdq2ps   ymm3, ymm13
    vaddps      ymm10, ymm10, ymm2
    vaddps      ymm9, ymm9, ymm3
    vcvtdq2ps   xmm4, xmm12
    vcvtdq2ps   xmm5, xmm11
    vaddps      xmm8, xmm8, xmm4
    vaddps      xmm7, xmm7, xmm5
    vpxor       xmm14, xmm14, xmm14
    vpxor       xmm13, xmm13, xmm13
    vpxor       xmm12, xmm12, xmm12
    vpxor       xmm11, xmm11, xmm11
.endm

.macro PROLOGUE
    vpxor       xmm14, xmm14, xmm14
    vpxor       xmm13, xmm13, xmm13
    vpxor       xmm12, xmm12, xmm12
    vpxor       xmm11, xmm11, xmm11
    vxorps      xmm10, xmm10, xmm10
    vxorps      xmm9, xmm9, xmm9
    vxorps      xmm8, xmm8, xmm8
    vxorps      xmm7, xmm7, xmm7
.endm

.macro EPILOGUE
    vmovups     [r8], ymm10
    vmovups     [r8 + 32], ymm9
    vmovups     [r8 + 64], xmm8
    vmovups     [r8 + 80], xmm7
    vzeroupper
    ret
.endm

    .globl ik_gemv2_q4_asm
    .type ik_gemv2_q4_asm, @function
    .p2align 5
ik_gemv2_q4_asm:
    PROLOGUE
    vmovdqa     ymm15, [rip + mask_0f]
.Lq4_outer:                         // groups of up to 8 super-blocks, then flush
    mov         r9, rcx
    cmp         r9, 8
    jbe         1f
    mov         r9, 8
1:  sub         rcx, r9
    .p2align 4
.Lq4_inner:
    SCALES      0
    Q4_CHUNK    0
    Q4_CHUNK    1
    Q4_CHUNK    2
    Q4_CHUNK    3
    add         rdi, 136
    add         rsi, 136
    add         rdx, 320
    dec         r9
    jnz         .Lq4_inner
    FLUSH
    test        rcx, rcx
    jnz         .Lq4_outer
    EPILOGUE
    .size ik_gemv2_q4_asm, .-ik_gemv2_q4_asm

// ---------------------------------------------------------------------------
// Q2: 72-byte super-blocks: sc[4] mn[4] qs[64]; chunk c (32 B) has slices
//   e0 = q & 3, e1 = (q>>4) & 3 (x1, group 2c), e2 = q & 0xc, e3 = (q>>4) & 0xc
//   (x4, group 2c+1); scale lanes for group A are pre-multiplied by 4.
// ---------------------------------------------------------------------------
.macro Q2_CHUNK c, gA, gB
    vmovdqu     ymm2, [rdi + 8 + 32*\c]
    vpsrlw      ymm3, ymm2, 4
    vpand       ymm4, ymm2, [rip + mask_03]        // e0
    vpand       ymm5, ymm3, [rip + mask_03]        // e1
    vpand       ymm2, ymm2, [rip + mask_0c]        // e2
    vpand       ymm3, ymm3, [rip + mask_0c]        // e3
    vpmaddubsw  ymm4, ymm4, [rdx + 128*\c]
    vpmaddubsw  ymm5, ymm5, [rdx + 128*\c + 32]
    vpmaddubsw  ymm2, ymm2, [rdx + 128*\c + 64]
    vpmaddubsw  ymm3, ymm3, [rdx + 128*\c + 96]
    vpaddw      ymm4, ymm4, ymm5                   // pA
    vpaddw      ymm2, ymm2, ymm3                   // pB
    vpshufb     ymm5, ymm0, [rip + shuf_g\gA]
    vpshufb     ymm3, ymm0, [rip + shuf_g\gB]
    vpmaddwd    ymm4, ymm4, ymm5
    vpmaddwd    ymm2, ymm2, ymm3
    vpaddd      ymm4, ymm4, ymm2
    vpaddd      ymm14, ymm14, ymm4
    // row 1
    vmovdqu     ymm2, [rsi + 8 + 32*\c]
    vpsrlw      ymm3, ymm2, 4
    vpand       ymm4, ymm2, [rip + mask_03]
    vpand       ymm5, ymm3, [rip + mask_03]
    vpand       ymm2, ymm2, [rip + mask_0c]
    vpand       ymm3, ymm3, [rip + mask_0c]
    vpmaddubsw  ymm4, ymm4, [rdx + 128*\c]
    vpmaddubsw  ymm5, ymm5, [rdx + 128*\c + 32]
    vpmaddubsw  ymm2, ymm2, [rdx + 128*\c + 64]
    vpmaddubsw  ymm3, ymm3, [rdx + 128*\c + 96]
    vpaddw      ymm4, ymm4, ymm5
    vpaddw      ymm2, ymm2, ymm3
    vpshufb     ymm5, ymm1, [rip + shuf_g\gA]
    vpshufb     ymm3, ymm1, [rip + shuf_g\gB]
    vpmaddwd    ymm4, ymm4, ymm5
    vpmaddwd    ymm2, ymm2, ymm3
    vpaddd      ymm4, ymm4, ymm2
    vpaddd      ymm13, ymm13, ymm4
.endm

    .globl ik_gemv2_q2_asm
    .type ik_gemv2_q2_asm, @function
    .p2align 5
ik_gemv2_q2_asm:
    PROLOGUE
.Lq2_outer:
    mov         r9, rcx
    cmp         r9, 8
    jbe         1f
    mov         r9, 8
1:  sub         rcx, r9
    .p2align 4
.Lq2_inner:
    SCALES      1
    Q2_CHUNK    0, 0, 1
    Q2_CHUNK    1, 2, 3
    add         rdi, 72
    add         rsi, 72
    add         rdx, 320
    dec         r9
    jnz         .Lq2_inner
    FLUSH
    test        rcx, rcx
    jnz         .Lq2_outer
    EPILOGUE
    .size ik_gemv2_q2_asm, .-ik_gemv2_q2_asm

    .section .note.GNU-stack,"",@progbits
