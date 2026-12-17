// CPU side of the MoE: a spinning worker pool that computes the routed experts
// that are not resident on the GPU, for one layer at a time, as soon as the
// GPU publishes the routing in the mailbox.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include "mailbox.h"

// Experts kept on the CPU are stored in the GPU slot layout ("planes"): one
// contiguous image per expert = [gate planes][up planes][down planes].
struct CpuExpertLayer {
    uint32_t gu_type = 0, down_type = 0;
    size_t gate_off[4] = {0}, up_off[4] = {0}, down_off[4] = {0};
    std::vector<const uint8_t *> base; // per expert image in RAM (nullptr if static on GPU)
};

struct CpuMoeImpl;

class CpuMoe {
public:
    CpuMoe();
    ~CpuMoe();
    void start(int nthreads, Mailbox *mb, const std::vector<CpuExpertLayer> *layers, int hidden, int inter);
    void stop();
    // While active the workers spin on the mailbox; otherwise they sleep.
    void set_active(bool on);
    double busy_seconds() const; // time spent computing (for profiling)
private:
    CpuMoeImpl *d;
};
