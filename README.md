# Bare-metal-inference-engines

This will contain LLM inference engines for specific devices I have. The goal is to be able to run Qwen3.5-35B-A3B at an interactive speed across a variety of devices.

## Ordinary Dell laptop

Directory: [`i5-6300U-Qwen3.5-35B-A3B`](i5-6300U-Qwen3.5-35B-A3B/README.full.md)

### Specs

Laptop with an Intel Core i5-6300U (2 cores /
4 threads), 16 GB of RAM and no GPU.

### Description

Inference engine written from scratch in C11 with AVX2 for **Qwen3.5-35B-A3B**.
It depends only on libc, libm and pthreads, so there's no need for llama.cpp, ggml, BLAS or Python at runtime.


### Improvements made 

* custom 2-bit (experts) and 4-bit (most other layers) weight formats, sized so
  the whole model fits in 16 GB of RAM, with integer AVX2 kernels for them;
* a thread pool designed around the CPU's 15 W power limit;
* speculative decoding with the model's own multi-token-prediction head. It is
  exact: the output is identical to plain decoding.

### Performance

Real model, default settings, measured 2026-12-12:

| | |
|---|---|
| model file | 10.9 GB |
| generation speed | **13.5–14.4 tok/s** (12.6–12.8 without speculation) |
| prompt processing | ≈27–29 tok/s |
| perplexity (374-token sample) | 2.93, next-token top-1 accuracy 70.1% |

The main factor is free RAM, because the whole model file has to stay in memory.
In one run where the desktop had been pushed into swap, the same answer came
out at 5.2 tok/s. This machine's memory bandwidth (24–25 GB/s) caps
single-token generation at about 17 tok/s.

## Gaming laptop: Ryzen 7 5800H + RTX 3070 Laptop (8 GB)

Directory: [`R7-5800H-RTX3070-Qwen3.5-35B-A3B`](R7-5800H-RTX3070-Qwen3.5-35B-A3B/README.md)

### Specs

AMD Ryzen 7 5800H (8 cores / 16 threads), 13.9 GB RAM visible to WSL2, NVIDIA RTX 3070
Laptop GPU with 8 GB VRAM (~7.1 GB usable under WSL2), PCIe 3.0. Model: the Unsloth
`Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf` (16.8 GB, same architecture as Qwen3.5-35B-A3B).

### Description

A C++/CUDA engine (`qe`) that splits every MoE layer between GPU and CPU *by expert*. It keeps
the dense weights, the most-used experts (from a usage profile) and an LRU expert cache fed over
PCIe on the GPU, and computes the remaining experts on 12 CPU threads, in parallel with the
GPU's own experts. GPU and CPU hand off through mapped pinned memory (~3 µs). A token is one
CUDA graph launch. Weights are used exactly as quantised in the GGUF.

### Performance

| | llama.cpp (`-ngl 99 --n-cpu-moe 24/25`) | qe |
|---|---:|---:|
| generation | 29–33 tok/s | **62–76 tok/s** |
| prompt processing (≈512–600 tokens) | 216–242 tok/s | **283–295 tok/s** |

Also includes an OpenAI-compatible server (`qe serve`) with tool calls and streaming.

## Usage (Dell laptop engine)

```sh
make && make check                    # build and run the test suite
python3 tools/export_tokenizer.py ~/qwen35/tokenizer.json qwen35.tok ~/qwen35/tokenizer_config.json
./ik-convert ~/qwen35 qwen35.ikm --tokenizer qwen35.tok   # once, ~35 min
./ik chat  -m qwen35.ikm              # interactive chat
./ik serve -m qwen35.ikm              # OpenAI-compatible API at http://127.0.0.1:8080/v1
```

`~/qwen35` is the original model download from Hugging Face (`Qwen/Qwen3.5-35B-A3B`,
≈70 GB). The server supports streaming and tool calls, so OpenAI-compatible
chat clients and coding agents can use it. `./ik` lists every command and option.
