# IK — a from-scratch CPU inference engine for Qwen3.5-35B-A3B

IK is a self-contained C11 + AVX2 inference engine written specifically for this
laptop (Intel Core i5-6300U, 2 cores / 4 threads, 16 GB DDR4, no discrete GPU)
and for **Qwen3.5-35B-A3B** (hybrid Gated-DeltaNet / gated-attention MoE,
35 B total / 3 B active parameters, with a multi-token-prediction head).
It has no dependencies beyond libc, libm and pthreads: no llama.cpp, ggml,
ollama, vLLM, BLAS or Python at runtime.

```
src/quant.[ch]      weight formats, quantisers, AVX2 integer kernels
src/kernels_x86.S   hand-scheduled assembly for the 2-row single-token Q4/Q2 kernels
src/model.[ch]      model file loading (mmap), forward pass, KV/recurrent state, MTP
src/threadpool.*    preemption-tolerant spinning fork/join pool
src/engine.[ch]     prefill / decode loop, adaptive MTP self-speculative decoding
src/tokenizer.[ch]  byte-level BPE (Qwen3.5 pre-tokenizer re-implemented by hand)
src/sampler.[ch]    greedy / temperature / top-k / top-p / min-p, speculative sampling
src/server.c        `ik serve`: OpenAI-compatible HTTP API, chat template, tool-call parsing
src/main.c          `ik` CLI: run, chat, serve, bench, info, tokenize, ppl
tools/convert.c     `ik-convert`: HF safetensors (BF16) -> .ikm, quantising on the fly
tools/*.py          tokenizer export, Unicode table generation (stdlib only)
tests/              kernel tests, pure-Python reference model, end-to-end checks
```

## Results on this laptop

### With the real Qwen3.5-35B-A3B weights

| check | result |
|---|---|
| conversion (`ik-convert`, default preset) | 36 min, 10.9 GB file |
| perplexity on `tests/ppl_sample.txt` (374 tokens) | **2.93**, next-token top-1 accuracy 70.1% |
| greedy answers / thinking-mode answers | correct and coherent (e.g. "The capital of France is Paris.", working palindrome / merge-sorted-lists code with complexity analysis) |
| speculative vs plain greedy output | byte-identical (K = 1 and 2), and identical across repeated runs |
| MTP draft acceptance (thinking mode, sampling) | 77–89% across runs (82% on the 200-token answer below, 85% on the 600-token one) |
| decode, 200-token answer, default settings (MTP speculation) | **13.5–14.4 tok/s** (3 runs) |
| decode, 200-token answer, plain (`--spec 0`) | 12.6–12.8 tok/s (3 runs) |
| decode, 600-token answer, default settings (~44 s) | **13.5 tok/s** (2 runs) |
| decode, same 200-token answer, low free RAM (6 GB in swap) | 5.2 tok/s (1 run) |
| prompt processing (28-token prompt) | ≈29 tok/s |

Speeds measured on 2026-12-12 with the default preset, thinking mode on, default
sampling (temperature 0.6, top-k 20, top-p 0.95), `--seed 7`, and the prompt
"Write a Python function that checks whether a string is a palindrome, then
explain its complexity." The 5.2 tok/s run used the same binary and produced
the same text as the fast runs (identical draft count and acceptance), and an
external stopwatch on the output agreed with the engine's timer. It ran after
repeated model loads had pushed desktop applications into swap; the 10.9 GB file
does not fit in RAM next to the desktop, so part of it is most likely re-read
from disk on every token in that state (not confirmed with disk counters).
Free RAM is therefore the largest single factor in the speed you will see.
Earlier measurements on this laptop gave ≈9–9.5 tok/s plain on short replies
and 6.6 tok/s plain / 7.1 tok/s with speculation once the 15 W limit had
brought the clock down to ~1.9 GHz.

The real model runs at the same per-token speed as the synthetic one below when
both are measured in the same machine state (170 vs 168 ms/token sustained,
106 vs 105 ms/token at turbo clocks). The model file is mapped with
`MAP_POPULATE`, so the first start after boot reads it from disk (~20 s) and
generation then runs at full speed from the first token.

### Synthetic full-shape model

The real checkpoint was deliberately not downloaded, so speed is measured on a
**synthetic model with the exact Qwen3.5-35B-A3B shapes** (40 layers, hidden
2048, 248 320 vocab, DeltaNet/attention/MTP dimensions, 8-of-N experts of size
512) and random weights, quantised with the default preset. Only the number of
experts per layer is reduced (32 instead of 256) so the file fits in RAM next to
the desktop; per-token work and bytes moved are identical, because each token
still runs 8 experts per layer. (`./ik-convert --synthetic models/synth32.ikm --experts 32`
re-creates it; `./ik bench -m models/synth32.ikm -v` reproduces the numbers.)

| measurement (4 threads, desktop session running) | result |
|---|---|
| single-token decode, first ~30 s (25 W turbo budget) | **79–80 ms/token = 12.5 tok/s** |
| single-token decode, sustained (15 W package limit)   | ≈110 ms/token = 9 tok/s (up to ~120 ms while the desktop is busy) |
| prompt processing (batches of 64)                     | ≈27 tok/s |
| 2-token MTP verify pass vs plain step                 | 125 ms vs 80 ms (1.55×) |
| `--vocab-limit 65536` (lossy)                          | output head 18 → 5 ms/token, ≈10% faster overall |

Per-token time at burst clocks (`ik bench -v`): DeltaNet/attention input
projections 24.0 ms, output projections 10.1 ms, DeltaNet recurrence 7.6 ms,
attention 1.1 ms, expert gate/up 14.2 ms, expert down 9.3 ms, output head
12.2 ms, everything else ≈1 ms. The dense projections and the output head run at
18–21 GB/s, i.e. 75–85% of the read bandwidth this machine can deliver
(24–25 GB/s with 4 threads and ≈22 GB/s with 2, measured on 2026-12-12 with an
AVX2 streaming-read loop over 1 GiB; an earlier measurement gave ≈20 GB/s), and
the whole token moves ≈1.46 GB in 80 ms (≈18 GB/s). On 2026-12-12 the same
benchmark measured 84–88 ms/token (11.5–11.9 tok/s) with the desktop running.

### How far that is from 20 tok/s, and why

* **Bandwidth roofline.** Exact decoding of one token has to read ≈1.3 GB of
  quantised weights plus 120 MB of DeltaNet state. At the measured 24–25 GB/s
  that is ≥57–60 ms, i.e. **≈17 tok/s is the ceiling for single-token decoding**
  at these bit widths; IK's 80–88 ms/token is ≈70% of it (the earlier estimate
  of ≈91% assumed a 20 GB/s ceiling). 20 tok/s single-token would need
  ≤1.25 GB/token, i.e. roughly 3.5 bits per weight for the always-active layers
  instead of 4.25.
* **Speculation is the only way past that ceiling**, and IK implements it
  (MTP self-speculation, output-exact). On this CPU it is limited by compute,
  not memory: a 2-token verify pass costs 1.55× a plain step, because the
  second token brings its own 8 experts per layer and the int8 kernels are
  compute-bound once two tokens share each weight read. With the real weights
  the MTP head's acceptance was 77–89%, and speculation took 200-token answers
  from 12.7 to 13.8 tok/s on average (+9%). The engine pauses drafting
  automatically when acceptance falls below 50%. A controlled test on the
  synthetic model, counting the cost of replaying rejected drafts, put the
  break-even point nearer 80% acceptance on this CPU.
* **Power.** The i5-6300U is held at 15 W after ~28 s, which costs ≈25–35% of
  burst speed in long generations, and the desktop session itself (compositor,
  IDE) takes most of one hardware thread.

So on this machine, measured on 2026-12-12 with the real model, the result is
13.5–14.4 tok/s with speculation (12.6–12.8 tok/s plain) on 200-token answers
and 13.5 tok/s over a 600-token answer, i.e. roughly 70% of the 20 tok/s target.
The 600-token runs (~44 s) did not show the drop to ≈7.1 tok/s that earlier
measurements attributed to the 15 W limit. The largest practical factor is free
RAM: the same binary gave 5.2 tok/s when the desktop had been pushed into swap.

### Why the sustained regime is slower: memory and compute share the power budget

Measured for 60 s each under the 15 W limit: pure streaming reads sustain
16 GB/s, the Q4 kernel on cache-resident data sustains 36 GMAC/s, but the real
mat-vec (both at once) reaches 10 GB/s ≈ 18 GMAC/s, i.e. 10/16 + 18/36 ≈ 1.
At the power cap, bytes moved and multiply-adds draw from the same budget, so
their costs add rather than overlap. Per token that is roughly
2.95 GMAC / 36 + 1.4 GB / 16 ≈ 82 + 87 ms, which matches the ~150 ms observed
without speculation: in this regime every byte *and* every multiply-add has to
go, and neither alone is the bottleneck.

### What was tried to get closer (all measured on the real model)

| idea | outcome |
|---|---|
| idle worker threads block on a futex after 30 µs instead of spinning | **+8.5% sustained**: spinning cores were spending the shared 15 W budget |
| MTP draft head scores the first 65 536 vocabulary rows (was 32 768) | acceptance 79% → 86%, +4% |
| speculation depth K = 2 / 3 | 2.54 / 1.95 tokens per pass but slower than K = 1 (each extra verified token costs ~0.55 of a plain step) |
| acceptance-window adaptive policy (instead of comparing step timings, which drift with the clock) | no more false pauses of drafting |
| vectorised DeltaNet conv/SiLU and gated norm, cached RoPE tables | DeltaNet phase −14% |
| batch-invariant multi-column kernels (k folded into int16 scales) | exactness restored at ~pre-fix speed |
| hand-scheduled assembly for the 2-row decode kernels (`src/kernels_x86.S`, bit-identical; `IK_NO_ASM=1` disables) | +9–12% kernel throughput at turbo clocks; **no change sustained**: under the cap speed follows energy per token, and asm removes stall cycles, not instructions or bytes |
| iGPU offload through Vulkan (own SPIR-V generator) | GPU ≈9 GB/s, 1.35 ms per sync, heap smaller than the model → slower; parked in `experimental/gpu/` |
| exact top-k output head via low-rank screening | hidden states keep ~84% of their norm outside the head's top-256 subspace → bound useless; dropped |
| table-lookup (T-MAC style) kernels | 2-bit +46% in isolation before scales/tables, 4-bit slower, needs 7-bit tables → net ~7%, dropped |
| `--experts 6` (opt-in; the MTP draft layer keeps all 8) | perplexity 11.34 vs 11.33 on 1 200 tokens, draft acceptance 85%, **7.4 tok/s sustained (+5%)**; 5 experts: +4.7% perplexity, 4: +13.7% |
| `--expert-p P` dynamic pruning by routing mass | Qwen's routing is flat: p = 0.8 still runs 5.95 experts on average (+1.3% perplexity) |
| `--vocab-limit 65536` (lossy, opt-in) | output head 3.5× cheaper, but symbols such as ≈ → × become ungeneratable |

## Using it

Build (gcc, any recent Linux):

```sh
make            # ik, ik-convert, test binaries
make check      # full test-suite (needs python3, ~2 min)
```

Get the model (≈70 GB of BF16 safetensors) and convert it once. Conversion
streams tensors from the memory-mapped shards and needs ~2 GB of RAM; it takes
roughly 20–30 minutes on this machine (most of it is the quantiser's scale search).

```sh
huggingface-cli download Qwen/Qwen3.5-35B-A3B --local-dir ~/qwen35   # or any other way
python3 tools/export_tokenizer.py ~/qwen35/tokenizer.json qwen35.tok ~/qwen35/tokenizer_config.json
./ik-convert ~/qwen35 qwen35.ikm --tokenizer qwen35.tok             # preset "default"
```

Run:

```sh
./ik chat -m qwen35.ikm                         # interactive, thinking mode on
./ik chat -m qwen35.ikm --no-think              # skip the <think> block
./ik run  -m qwen35.ikm -p "Write a haiku about caches" -n 200
./ik bench -m qwen35.ikm                        # decode speed + per-op profile
```

Useful options (`./ik` prints them all): `-t` threads (default 4), `-c` context
(default 8192), `--temp/--top-k/--top-p/--min-p` (defaults follow Qwen's
recommendation for thinking mode: 0.6 / 20 / 0.95), `--spec K` MTP draft tokens
per step (default 1, `0` disables), `--draft-vocab N` (default 65536),
`--experts N` and `--vocab-limit N` (lossy speed-ups, see results), `--mlock` to
pin the model in RAM. `ik ppl -m model.ikm -p file.txt` measures perplexity.

### OpenAI-compatible server

```sh
./ik serve -m models/qwen35.ikm            # http://127.0.0.1:8080/v1
```

Any OpenAI-compatible client or agent harness can use it: base URL
`http://127.0.0.1:8080/v1`, any API key, model `qwen3.5-35b-a3b`. Supported:
`POST /v1/chat/completions` (streaming and non-streaming, `tools` /
`tool_calls`, `temperature`, `top_p`, `top_k`, `min_p`, `max_tokens`, `stop`,
`seed`, `stream_options.include_usage`) and `GET /v1/models`.

* The Qwen3.5 chat template is implemented in C (tools block, XML tool calls,
  merged tool responses, think-block handling) and checked byte-for-byte against
  a transcription of the official Jinja template (`make check`).
* Model output is parsed back: `<think>` text → `reasoning_content`,
  `<tool_call>` blocks → `tool_calls` with argument types taken from each tool's
  JSON schema.
* Thinking is off by default for agent use (`--think` turns it on; requests can
  set `chat_template_kwargs.enable_thinking`).
* Processed prompts are reused: a request that extends the previous
  conversation continues from the live state; otherwise the server resumes from
  a state snapshot (system block, end of each previous prompt). Two independent
  slots (`--slots`) keep a harness's side requests from evicting the main
  conversation. In a tool loop the follow-up request typically re-reads only the
  tool result (e.g. 56 of 412 tokens).
* Defaults: context 32768 (`-c`), 4096 max completion tokens (`-n`), K = 1 MTP
  speculation. One request is served at a time.

**Memory.** The default preset produces a ≈10.9 GB file (experts 2.25 bits per
weight, everything that runs for every token at 4.25 bits). The file is
`mmap`ed; for full speed the whole file must stay in the page cache, so close
large applications (browser, IDE) before chatting. With less free RAM the
kernel pages rarely-used experts in from SSD and generation slows down
proportionally to the miss rate.

Presets (`--preset`), or per-category overrides (`--type-exp_gu q3`, …):

| preset   | experts (gate/up, down) | attention / DeltaNet / lm_head | file size* |
|----------|-------------------------|--------------------------------|-----------:|
| default  | Q2 / Q2                 | Q4 / Q4 / Q4                   | 10.9 GB    |
| fast     | Q2 / Q2                 | Q3 / Q3 / Q3                   | 10.7 GB    |
| quality  | Q3 / Q3                 | Q4 / Q4 / Q4 (shared expert Q8)| 15.1 GB    |

\* Qwen3.5-35B-A3B including the MTP head (`--no-mtp` saves 0.25 GB and disables
speculative decoding). `quality` does not fit in 16 GB next to a desktop session.
`fast` is smaller but not faster: the Q3 kernel is compute-bound at the same
speed as Q4 on this CPU.

## How it works

### Where the time has to go

Per generated token the model executes ≈2.95 G multiply-accumulates:
1.0 G in 8 routed experts × 40 layers, 1.27 G in the DeltaNet / attention
projections, 0.13 G in shared experts, 0.51 G in the 248 k-entry output head.
At 2.25–4.25 bits per weight that is ≈1.3 GB of weights per token, plus 120 MB of
DeltaNet recurrent state (32 heads × 128 × 128 fp32 per layer, read and written
every token). Measured on this machine: 24–25 GB/s of read bandwidth with all
four hardware threads and ≈15 GB/s from a single thread (2026-12-12, AVX2
streaming-read loop; an earlier measurement gave ~20 GB/s and ~8 GB/s), and
~35 GMAC/s of int8 throughput per core with the kernels below. Single-token
decode is therefore bandwidth-bound and multi-token work (prefill, speculative
verification) is compute-bound. On top of that the CPU is limited to 15 W
sustained (25 W for ≈28 s), so instruction count directly sets the sustained
clock.

### Weight formats (src/quant.h)

All quantised formats use 256-weight super-blocks split into four 64-weight
groups with an 8-bit scale and an 8-bit min (asymmetric, `w = d·sc·q − dmin·mn`),
and a per-row float `d`/`dmin` header:

| type | bits/weight | used for |
|------|------------:|----------|
| Q2   | 2.25 | routed experts |
| Q3   | 3.25 | optional |
| Q4   | 4.25 | attention, DeltaNet, shared experts, embeddings, output head |
| Q8   | 8.5  | router, DeltaNet β/α projections (small, precision-sensitive) |

The quantiser does a weighted least-squares search per group (scale and offset
re-fit over 17 candidate grids), then re-fits the levels after the 8-bit scale
quantisation.

The bit layouts are designed for the kernels rather than for generality: the
2-bit layout puts the four 32-weight slices of a 128-weight chunk at bit offsets
0/4 (×1) and 2/6 (×4) so all four slices come out with one shift and four masks;
the ×4 factor is folded into the per-group scale.

### Kernels: whole rows in the integer domain

Activations are quantised per vector to int8 as `D · k_b · q` with one float `D`
per vector and a 4-bit integer sub-scale `k_b` per 256-block. Because `k_b` and
the 8-bit group scales are small integers, their product fits in int16 and is
applied by the same `vpmaddwd` that widens the `vpmaddubsw` partial sums, and the
min-correction term is an int16 dot product of `(mn·k_b)` with precomputed group
sums. A whole row therefore accumulates in int32 (flushed to float every 2048
weights to rule out overflow) and touches floating point once per row. This
removed the per-super-block float epilogue that was costing ~45% of kernel time
(26.9 → 36 GMAC/s per core for Q4 in isolation). Two rows are processed per call
to interleave dependency chains. Multi-column (prefill / verification) kernels
process 2 rows × up to 4 tokens per weight unpack.

All kernels are checked against a scalar dequantise-and-dot reference
(`./test-quant`).

### Forward pass (src/model.c)

* **Gated DeltaNet** layers: one fused projection pass (qkv, z, β, α), then one
  task per value head that runs the causal depthwise conv + SiLU for its
  channels, L2-normalises q/k, and applies the gated delta rule
  `S ← g·S + k(β(v − g·Sᵀk))ᵀ, o = Sᵀq` as two passes over the 64 KB head state
  (which stays in L2 across the tokens of a batch), followed by the gated RMSNorm.
* **Gated attention** layers: q/gate interleaved per head, per-head zero-centred
  RMSNorm on q/k, partial RoPE (64 of 256 dims), fp16 KV cache, chunked
  flash-decoding style attention with a final merge, sigmoid output gate.
* **MoE**: router + shared-expert gate in one Q8 mat-vec, softmax top-8 with
  renormalisation, then gate/up and down projections scheduled as units that
  each stream one contiguous block of one expert's rows (thread-private
  accumulators for the down projection), the shared expert as a ninth slot.
* Zero-centred RMSNorm weights (`1 + w`) are folded at conversion time; shared
  gate/up and β/α projections are concatenated so each needs a single pass.
* Weights are `mmap`ed straight from the model file; nothing is copied.

### Threads

A persistent pool of 4 threads (one per hardware thread). Every task hands out
work through an atomic counter, and the pool's join only waits for threads that
actually picked up work, so a worker that the desktop preempts cannot stall a
dispatch (an early version that waited for all workers to check in lost 30–40%
to preemption). Idle workers spin for 30 µs and then block on a futex: under
the 15 W package limit, spinning cores take power from the working ones
(`IK_SPIN_US` overrides the threshold).

### Speculative decoding with the built-in MTP head

Qwen3.5 ships a multi-token-prediction layer (one full-attention MoE layer
reading `[norm(embed(x_{t+1})), norm(h_t)]`). IK uses it as a draft model:

* drafting runs the MTP layer (with its own KV cache, kept in sync by batched
  catch-up passes) and an output head restricted to the first 64 k vocabulary
  rows (`--draft-vocab`);
* the main model verifies `1 + K` tokens in one pass, sharing every weight read;
* DeltaNet state can't be truncated like a KV cache, so verification writes the
  new state to a second buffer (streaming stores) and keeps the old one; a full
  accept is a pointer swap, a partial accept replays the accepted tokens'
  saved (q, k, v, g, β) through the recurrence; conv state is rebuilt from the
  saved inputs;
* acceptance follows standard speculative sampling (greedy: argmax match), so
  the output distribution is exactly the model's;
* **adaptive**: a 2-token verify pass costs ≈1.5× a plain step on this CPU
  (the second token's experts must also be streamed), so drafting pays off above
  ≈50% acceptance; the engine pauses drafting for a while whenever acceptance
  over the last 16 drafts falls below that.

### Tokenizer

Byte-level BPE with the Qwen3.5 pre-tokenizer regex re-implemented as a
hand-written matcher over Unicode general categories (tables generated from
Python's `unicodedata`), added/special tokens matched first, merges ranked in a
hash table. `tools/export_tokenizer.py` converts `tokenizer.json`; the result is
embedded in the `.ikm` file.

## Verification

`make check` runs:

1. `test-quant`: every kernel (1–6 columns, 1–7 rows) against a scalar reference.
2. A pure-Python float64 implementation of Qwen3.5-MoE
   (`tests/ref_forward.py`, transcribed from the Hugging Face modelling code and
   vLLM's MTP module) on a randomly initialised tiny checkpoint written in the
   exact Hugging Face tensor layout (`tests/make_tiny.py`: fused expert tensors,
   per-expert MTP tensors, BF16). The engine's logits and MTP logits must match
   to 1e-3 of their RMS in batch prefill, token-by-token decode and
   verify/rollback modes (they match to ≈3e-4). Injected architecture bugs
   (wrong k-head mapping, wrong q/gate split) are caught.
3. Quantised kernels vs the same model stored as float with identical
   quantisation error, for every preset.
4. Speculative decoding (K = 1…3, adaptive on/off, restricted draft vocabulary,
   oracle drafts that are mostly right, multi-turn continuation) must reproduce
   plain greedy decoding token-for-token.
5. Batch invariance: every kernel returns bit-identical results for a token
   whether it is computed alone or together with other tokens (verification
   batches), the MoE sums each token's experts in its own routing order, and
   attention uses fixed 256-position chunks. Without this, real-weight greedy
   decoding diverged at near-ties between plain and speculative runs.

`./ik ppl -m model.ikm -p file.txt` reports perplexity and top-1 accuracy of a
text, a quick numerical health check for a converted model.

The tokenizer is cross-checked against an independent Python BPE built directly
from `tokenizer.json` (`tests/tok_test.py`).

## Limitations

* Text only (the vision tower is ignored); no NFC normalisation of input text.
* Thinking-mode history is kept verbatim in the context (the official template
  strips earlier `<think>` blocks).
* `--vocab-limit` is lossy by design (tokens outside the limit can never be
  produced); it is off by default.
* The DeltaNet state is kept in fp32 (as the model config requests); that is
  120 MB of memory traffic per token which could be halved with fp16 at some
  risk to long-context accuracy.
