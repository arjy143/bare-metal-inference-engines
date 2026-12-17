// Hybrid CPU+GPU inference engine for Qwen3.5/3.6-35B-A3B (GGUF, qwen35moe).
//
// GPU (RTX 3070 Laptop, 8 GB): all dense weights (attention, DeltaNet, shared
// experts, routers, output head), the recurrent/KV state and the most
// frequently routed experts. CPU (Ryzen 7 5800H): every other expert, computed
// by a spinning thread pool while the GPU runs its own experts for the same
// layer. GPU and CPU hand off through mapped pinned memory (~3 us round trip);
// a whole token is one CUDA graph launch.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

struct EngineOptions {
    std::string model_path;
    std::string profile_path;   // expert usage profile ("" = default next to the binary / none)
    int max_ctx = 8192;
    int cpu_threads = 0;        // 0 = auto
    int vram_reserve_mb = 350;  // VRAM left free (driver, WSL)
    int max_gpu_experts = -1;   // cap on static GPU-resident experts (-1 = as many as fit)
    int dyn_slots = 16;         // dynamic (LRU, filled over PCIe) expert slots per layer
    int cache_admit_window = 8; // upload an expert after 2 misses within this many tokens (0 = every miss)
    int ram_headroom_mb = 2000; // RAM kept free when sizing the Q4L transcoding
    int q4l_budget_mb = 0;      // extra RAM for Q4L-transcoded experts (unused with the cache)
    bool verbose = true;
};

struct EngineStats {
    long tokens = 0;
    long expert_calls = 0, expert_gpu = 0; // routed experts run, of which on GPU
};

struct EngineImpl;

class Engine {
public:
    Engine();
    ~Engine();
    bool load(const EngineOptions &o);
    // Reset the conversation state (position 0).
    void reset();
    // Park the CPU expert threads (they spin while generating).
    void idle();
    // Process one token at the current position. Returns the argmax of the
    // logits; if logits != nullptr the full vocabulary logits are copied there.
    int step(int token, float *logits = nullptr);
    // Process n tokens (prompt). Returns argmax after the last one; logits as in step().
    int prefill(const int *tokens, int n, float *logits = nullptr);
    int pos() const;
    int vocab() const;
    int max_ctx() const;
    // log-softmax probability of `target` for the logits of the last step (requires logits copy)
    const EngineStats &stats() const;
    // expert routing counts [n_layer][n_expert] accumulated since load
    std::vector<uint32_t> expert_counts();
    bool save_profile(const std::string &path);
    // the GGUF (for the tokenizer)
    const void *gguf() const;
    // State snapshots (for prompt caching in the server)
    size_t snapshot_bytes() const;
    void snapshot_save(std::vector<uint8_t> &out) const;
    void snapshot_load(const std::vector<uint8_t> &in);
private:
    EngineImpl *d;
};
