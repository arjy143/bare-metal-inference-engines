# Experimental: iGPU (Intel HD 520) offload via Vulkan — parked

Not built by default and not used by `ik`. Kept because the tooling works and
the measurements explain why it is not wired in.

* `spirv.py` — a small SPIR-V module builder (stdlib Python; no shader compiler
  is installed on the target machine).
* `gen_shaders.py` — generates Q4 mat-vec compute kernels (1–4 activation
  columns) into `gpu_shaders.h`.
* `gpu.c/.h` — Vulkan runtime (Mesa ANV): device setup, weight import, batched
  dispatch. `test_gpu.c` checks the kernels against a float reference.

Build/run from the repository root:

```sh
python3 experimental/gpu/gen_shaders.py experimental/gpu/gpu_shaders.h
gcc -O2 -march=native -std=gnu11 -Isrc experimental/gpu/test_gpu.c experimental/gpu/gpu.c \
    src/model.c src/quant.c src/threadpool.c -o test-gpu -lvulkan -lm -lpthread
IK_GPU_COPY=1 ./test-gpu models/qwen35.ikm
```

Findings on the i5-6300U / HD 520 (Mesa 25, i915):

| | result |
|---|---|
| kernel correctness | max error ~1e-6 vs float64 reference |
| zero-copy import of the mmap'd model (`VK_EXT_external_memory_host`) | device lost on first dispatch (read-only file pages); `IK_GPU_COPY=1` copies tensors instead |
| GPU heap | 7.75 GB — smaller than the 10.9 GB model, so only dense tensors could live there |
| empty submit + fence wait | 1.35 ms |
| Q4 mat-vec, output head (272 MB) | ~30 ms for 1–3 columns ≈ 9 GB/s (CPU: ~20 GB/s at burst clocks) |

Every layer alternates GPU mat-vecs with CPU-side recurrence/routing, so a
verify pass would need dozens of synchronisations at ≥1.35 ms each, and the
GPU's streaming bandwidth is below the CPU's while sharing the same 15 W
package budget. Offloading therefore loses on this machine.
