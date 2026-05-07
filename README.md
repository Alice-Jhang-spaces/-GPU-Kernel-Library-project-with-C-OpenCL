# Custom GPU Kernel Library (OpenCL)

A C++/OpenCL kernel library targeting performance-critical operators in modern
LLM and diffusion-model inference: **tiled GEMM** and a **fused multi-head
attention** (softmax(QKᵀ/√d)·V).

The project is structured as a baseline-vs-optimized study so that every
optimization is grounded in a measurable speedup on the same hardware.

## Operators

| Operator                | Files                                        | Optimizations                                                                       |
| ----------------------- | -------------------------------------------- | ----------------------------------------------------------------------------------- |
| GEMM (FP32)             | `kernels/gemm_naive.cl`, `gemm_tiled.cl`, `gemm_tiled_vec.cl` | Local-memory tiling, coalesced global loads, `float4` vectorization, register blocking |
| Fused attention (FP32)  | `kernels/attention.cl`                       | Tiled QKᵀ + online softmax + V matmul in one kernel, local-memory staging          |

## Why these kernels

- **GEMM** dominates the runtime of LLM linear layers and diffusion U-Net
  projections. It is the canonical case for studying memory-hierarchy and
  parallelism trade-offs on a GPU.
- **Fused attention** removes two intermediate `O(N²)` writes (the score matrix
  and the softmax output) and is the structural pattern used by FlashAttention.
  A non-fused, three-kernel reference is included for comparison.

## Optimization techniques applied

1. **Local-memory tiling** — each work-group cooperatively stages a `BLOCK×BLOCK`
   tile of A and B into `__local` memory, reducing global-memory traffic by a
   factor of `BLOCK`.
2. **Coalesced global access** — work-items in a sub-group load contiguous
   elements along the fastest-moving axis.
3. **Vectorization** — `float4` loads/stores in the vectorized GEMM raise
   per-instruction memory throughput.
4. **Register blocking** — each work-item computes a `T_M × T_N` micro-tile of
   C, lifting arithmetic intensity above the bandwidth roof.
5. **Kernel fusion** — the attention kernel computes scores, softmax, and the
   `S·V` product in a single launch, holding intermediates in registers and
   local memory.

## Build

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Requires a C++17 compiler and an OpenCL 1.2+ ICD loader (`OpenCL::OpenCL`).

## Benchmarks

```bash
./build/bench_gemm        # sweeps M=N=K in {512, 1024, 2048, 4096}
./build/bench_attention   # sweeps (batch, heads, seq, head_dim)
```

Each benchmark prints GFLOP/s, GB/s, and the speedup of every kernel relative
to the naive baseline, and verifies numerical correctness against a CPU
reference (max abs error reported).

## Layout

```
include/cl_utils.hpp     OpenCL platform/device/program helpers
src/cl_utils.cpp
src/bench_gemm.cpp       GEMM correctness + perf harness
src/bench_attention.cpp  Attention correctness + perf harness
kernels/*.cl             OpenCL C kernels (loaded at runtime)
```
