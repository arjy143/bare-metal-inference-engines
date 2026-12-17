# qe — a hybrid CPU + GPU inference engine for Qwen3.5/3.6-35B-A3B

`qe` is a from-scratch C++/CUDA inference engine built for one machine and one
model:

* **Laptop:** AMD Ryzen 7 5800H (8 cores / 16 threads), 13.9 GB RAM visible to WSL2,
  NVIDIA RTX 3070 Laptop GPU (8 GB, ~7.1 GB usable under WSL), PCIe 3.0, WSL2 on Windows.
* **Model:** `Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf` (Unsloth, 16.8 GB, same architecture as Qwen3.5-35B-A3B:
  hybrid Gated-DeltaNet / gated attention, 256 experts of which 8 are routed per token).

It reads the GGUF file directly, uses the weights exactly as they are quantised there
(IQ3_XXS / IQ4_XS / Q5_K / Q6_K experts, Q8_0 attention, Q6_K output head; nothing is
re-quantised), and depends only on the CUDA runtime. llama.cpp is not used at runtime.

## Results

Measured on 2026-12-17 on this laptop. The baseline is llama.cpp (build 08bc21b, CUDA) with the
fastest settings found for it: `-ngl 99 --n-cpu-moe 24/25 -t 8`. With fewer CPU MoE layers the
weights no longer fit in VRAM: WSL then spills silently into system RAM, and speed collapses to
about 10 tok/s.

| | llama.cpp (best settings) | **qe** | |
|---|---:|---:|---:|
| generation, 128 tokens | 29–33 tok/s | **62–72 tok/s** | ≈2.2× |
| generation, 300 tokens (3 different prompts) | — | **66–76 tok/s** | |
| prompt processing, 512–600 tokens | 216–242 tok/s | **283–295 tok/s** | ≈1.25× |
| prompt processing, 1 870 tokens | — | **≈330–350 tok/s** | |
| perplexity, `README.full.md` of the i5 engine, 512-token chunks, 3 chunks | 9.38 (`-ub 1`) | 9.42 | same model |

The ranges are run-to-run spread. The laptop throttles when CPU and GPU stay busy, so
back-to-back runs vary by ±7%. Output quality is the model's own: logits agree with llama.cpp
to within the difference between llama.cpp's own batched and single-token modes
(first-chunk perplexity 7.48 for qe vs 7.44 and 7.52 for llama.cpp's two modes).

Per generated token, in steady state on the default `bench` prompt:

| | time |
|---|---:|
| GPU: attention / DeltaNet / norms / router, 40 layers | ≈6.0 ms |
| GPU experts (the routed experts held on the GPU + shared expert); runs while the CPU works | (1.9 ms) |
| waiting for the CPU experts | ≈4.4 ms |
| output head (248k × 2048, Q6_K) | ≈1.1 ms |
| **total** | **≈13.5 ms ≈ 74 tok/s** |

## How it works

### 1. Where the weights live

The quantised experts are 13.8 GB. Dense weights, the output head and state need 2.25 GB of
VRAM, which leaves ≈4.5 GB for experts, about a third of them. Each layer is split by expert,
not by layer as llama.cpp's `--n-cpu-moe` does:

* **Static GPU experts (≈2 650):** chosen from a usage profile (`qwen35.prof`) recorded by running
  ≈12k tokens of mixed text through the model (`qe profile`, `calib/`). Routing is very skewed in
  later layers. On text the profile has not seen they cover 40–60% of routed experts.
* **Dynamic GPU cache (16 slots per layer):** an LRU cache filled over PCIe in the
  background with experts that just ran on the CPU. An expert is admitted only after it missed
  twice within 8 tokens, because one-off experts just pollute the cache. Routing has strong
  token-to-token locality. On a topic the profile has never seen (Roman history), CPU experts per
  token fell from 231 to ≈100, with ≈28 uploads per token.
* **Everything else stays in RAM** (≈10.7 GB) and is computed by the CPU.

### 2. One layer, two devices, no idle handoffs

A token is a single CUDA graph launch. For each layer the GPU runs attention or DeltaNet and then
the router. The router's last block picks the top 8 experts and splits them into GPU-resident
and CPU-resident sets. It publishes the CPU set and the normalised hidden state into **mapped
pinned memory**, where 12 spinning CPU threads pick it up within ~1–3 µs. The GPU computes its
experts and the shared expert in parallel. Then one block spin-waits on a flag in host memory
for the CPU's partial sum, adds everything into the residual, and computes the next layer's
input norm. A GPU↔CPU round trip costs ~3 µs this way, so the CPU experts of all 40 layers are
on the critical path for only as long as they compute.

### 3. Kernels

* **GPU:** every quantised matrix is repacked losslessly at load time into aligned "planes"
  (quant values, scales and super-block scales as separate arrays). One 32-weight unit is then
  2–3 wide loads, fed to `dp4a` against Q8 activations. Decode GEMVs reach 385–410 GB/s
  (the card peaks at 439 GB/s).
* **Fusion:** RMSNorm, quantisation, routing, top-k and residual adds are fused into
  neighbouring kernels ("last block finishes the job"). DeltaNet runs as one 512-thread
  kernel per head with the state in registers, and attention is flash-decoding style.
* **CPU:** AVX2 integer kernels for IQ3_XXS / IQ4_XS / Q5_K / Q6_K working on the same plane
  layout, so a CPU expert can be DMA'd into a GPU cache slot without conversion.
  IQ3_XXS is compute-bound on this CPU (grid lookups), at ≈3.3 GB/s per core.

### 4. Prompt processing

Prompts of 16+ tokens go through a batched path in chunks of 512 tokens:

* **Dense layers:** multi-token kernels decode each weight unit once and reuse it for a tile of
  16 tokens and 2 rows held in registers. A conflict-free shared-memory layout made them 4.4×
  faster than the first version.
* **DeltaNet:** a sequential scan with the state in registers.
* **Attention:** causal attention over the chunk.
* **MoE:** each chunk's experts are split three ways per layer, using an online cost model:
  GPU-resident experts; the most-used CPU experts uploaded in bulk into the (temporarily
  borrowed) dynamic-cache memory; and the low-count tail computed on the CPU, all at the same
  time.

### Between tokens

The decode graph for the next token is launched while the current one runs: its first kernel
waits on a flag in mapped memory, so the GPU starts the next token a few µs after the host
writes the token's embedding. Before any other GPU work the waiting graph is released with a
skip flag that makes all its kernels return. The token embeddings (0.54 GB, Q8_0) are copied
to RAM when there is room, because a row read from the mapped file can cost a page fault on
the critical path. Together these cut the GPU's idle time between tokens from ≈220–580 µs to
≈30–75 µs (≈+2.5% generation speed, identical output).

### WSL2 lessons (measured, each one shaped the design)

* Kernel launches are batched by the driver until something flushes them, so every launch is
  followed by `cudaStreamQuery`. Without it, a launch can sit unsubmitted for milliseconds.
* `cudaMalloc` happily oversubscribes VRAM and silently pages to system RAM, so the VRAM
  budget is taken from `cudaMemGetInfo` with a reserve.
* Pinned memory is capped at ≈1 GB in total, so the CPU experts cannot be pinned. Uploads go
  through a small pinned staging ring.
* Kernels on different streams do **not** run concurrently, and a kernel queued behind a DMA on
  another stream blocks the decode stream for the whole DMA (3.4 ms for 32 MB). Plain DMAs do
  overlap with kernels. That is why cache uploads are pure DMAs of pre-repacked expert images.
* Logical CPUs `2k` and `2k+1` are SMT siblings. Pinning 8 threads to CPUs 0–7 gives only 4 cores.

### Things that did not pay off

| idea | outcome |
|---|---|
| Lossless IQ3_XXS → 4-bit transcoding for CPU experts (2× faster decode) | ~30% faster CPU experts, but +33% RAM and RAM is the binding constraint; left in `quants.cpp` unused |
| IQ3 pair lookup table (64k entries) on the CPU | slower: L2 misses |
| Gather instructions for IQ3 grid lookups on Zen 3 | slower than scalar loads |
| Splitting VRAM between full experts and gate/up-only experts | ≈8% modelled, not worth the extra sync |
| Uploading every cache miss | PCIe saturation raised GPU read latency; the admission rule beat it with 3× fewer uploads |
| IQ3_XXS CPU kernel variants (grid pairs built in 64-bit registers, sign expansion with vector ops, `vpgatherdd`, row-ahead software prefetch; `tests/bench_iq3.cpp`) | none faster than the scalar-lookup kernel; the CPU side is bound by both IQ3 decode (≈4 GB/s per core) and DRAM (≈27 GB/s) |
| GPU computing some CPU experts straight from pinned host memory | the link is PCIe 3.0 **x8** (6.6 GB/s): one expert takes ≈220 µs over PCIe vs ≈90 µs on the CPU |
| Finer work items in the CPU pool, 14–16 CPU threads | no gain within the noise / slower |

## Usage

```sh
make                       # needs nvcc (sm_86) and g++
./qe run   -m model.gguf -p "Explain how a CPU cache works"
./qe chat  -m model.gguf                     # interactive (thinking off; --think to enable)
./qe serve -m model.gguf --port 8080         # OpenAI-compatible: /v1/chat/completions, /v1/models
./qe bench -m model.gguf -n 300              # decode speed
./qe ppl   -m model.gguf -f text.txt         # perplexity (llama-perplexity protocol, --chunk 512)
./qe profile -m model.gguf -f calib/calib.txt --out qwen35.prof   # rebuild the expert profile
make check MODEL=model.gguf                  # kernel tests + a smoke test
```

`QE_MODEL=/path/to/model.gguf` can replace `-m`. Load time is ≈40 s.
Useful options: `-c` context (default 8192), `-t` CPU threads (12), `--temp/--top-k/--top-p/--min-p/--seed`
(default greedy for `run`; the server uses Qwen's recommended sampling), `--dyn N` cache slots per
layer, `--admit W`, `--reserve MB`.

The server is the i5 engine's server (chat template incl. tools in C, `<think>` and
`<tool_call>` parsing, streaming). Here it runs on a single slot, and a request that extends the
previous conversation continues from the live state.

Debug and profiling switches: `QE_PROF=1` (per-token GPU timeline), `QE_STAMP=1` (per-kernel times
inside the graph), `QE_KPROF=1`, `QE_PF_VERBOSE=1` (prefill split per layer), `QE_NO_CACHE=1`,
`QE_NO_BATCH=1`, `QE_TRACE=file` (routing trace), `QE_GAP=1` (GPU idle time between tokens),
`QE_NO_ARM=1` (no pre-launched graph), `QE_EMB_MMAP=1` (embeddings read from the mapped file).

## Verification

* `test-cpu-quants`: every AVX2 kernel (GGUF and plane layout, all formats) against a scalar
  dequantise-and-dot reference on real model rows.
* Perplexity against llama.cpp (above). `qe run` gives coherent answers, and multi-turn chat
  keeps its context.
* `qe cmp`: batched and token-by-token prompt processing pick the same next token. Their logits
  differ by less than two batched runs differ from each other (expert outputs are summed with
  atomics; the model's routing amplifies float-level differences).
* Server: plain, streaming, multi-turn and tool-call requests.

## Files

```
src/engine.cu      model loading, expert placement, CUDA graph, decode step, expert cache, prefill
src/kernels.cuh    decode kernels (GEMV, DeltaNet, attention, router, MoE, head, repack)
src/prefill.cuh    multi-token kernels (grouped expert GEMM, DeltaNet scan, causal attention)
src/cpu_moe.cpp    the spinning CPU expert pool and its mailbox protocol
src/quants.cpp     GGUF formats, AVX2 kernels (GGUF and plane layout), GPU plane repacking
src/gguf.cpp       GGUF parser
src/tok_gguf.cpp   tokenizer built from the GGUF vocab/merges (tokenizer.c from the i5 engine)
src/server.c       OpenAI-compatible server (from the i5 engine), server_glue.cpp adapts it
src/main.cpp       CLI
tests/             kernel tests and micro-benchmarks (make test-cpu-quants bench-cpu-moe bench-scaling bench-gemv bench-iq3)
calib/             calibration prompts/outputs used for qwen35.prof
```

## Limitations

* Text only. No MTP speculative decoding: this GGUF does not contain the MTP head.
* One conversation state; the server has no snapshot-based prefix cache.
* The chunked prefill's attention kernel is simple (no tensor cores), so prompt speed drops for
  very long prompts (≈225 tok/s at 4k tokens).
* RAM is tight: ≈10.7 GB for CPU experts out of 13.9 GB. WSL gets only half of the laptop's
  ≈30 GB by default. Raising it (`memory=24GB` under `[wsl2]` in `%UserProfile%\.wslconfig`)
  would make room for the lossless 4-bit transcoding of the IQ3 experts (≈30% faster CPU
  experts, +33% RAM), which is implemented in `quants.cpp` but not wired into the plane layout. With less free RAM the dynamic cache
  shrinks automatically; with much less the experts would swap.
* Speeds depend on the laptop's thermal state (±7%).
