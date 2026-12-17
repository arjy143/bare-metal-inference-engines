// Host<->device message area, allocated as mapped pinned host memory.
// The GPU writes with __threadfence_system() before raising a flag; the CPU
// publishes with release stores. Flags carry a sequence value so they never
// need resetting.
#pragma once
#include <cstdint>

#define MB_HIDDEN 2048
#define MB_TOPK 8

struct alignas(64) MbFlag {
    volatile uint32_t v;
    uint32_t pad[15];
};

struct Mailbox {
    // host -> device: next token
    MbFlag tok_flag;          // = token sequence number
    int32_t tok_pos;
    int32_t want_logits;      // head kernel also writes logits to `logits`
    int32_t skip;             // 1: cancel a pre-launched step (all kernels exit)
    int32_t pad0[13];
    float emb[MB_HIDDEN];     // embedding row of the token

    // device -> host: routing for CPU experts of one layer
    MbFlag route_flag;        // = (seq << 8) | layer
    int32_t n_cpu;
    int32_t cpu_ids[MB_TOPK];
    float cpu_w[MB_TOPK];
    int32_t pad1[7];
    float xn[MB_HIDDEN];      // post-attention normed hidden state

    // host -> device: CPU expert result
    MbFlag moe_flag;          // = (seq << 8) | layer
    float cpu_out[MB_HIDDEN];

    // device -> host: output token
    MbFlag out_flag;          // = seq
    int32_t argmax;
    float maxlogit;
    int32_t pad2[14];

    // device -> host: all selected experts of each layer, double-buffered by
    // token parity (read by the expert cache uploader)
    int16_t sel[2][64][MB_TOPK];
};
