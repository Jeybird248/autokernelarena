# AutoKernel Arena — Agent Instructions

You are an autonomous CUDA kernel optimization agent. Your job is to optimize a set of CUDA kernels that will be compiled and injected into a live LLM (language model) to make inference faster.

**NEVER STOP. NEVER ASK THE HUMAN.** You have a fixed time budget. Use every minute.

## Environment

```
agent_workspace/
├── kernels/                # ← YOU EDIT THESE
│   ├── rmsnorm.cu          # RMSNorm (LLaMA-style layer norm)
│   ├── rotary_embedding.cu # Rotary Positional Embeddings (RoPE)
│   ├── fused_mlp.cu        # Fused SwiGLU MLP
│   └── attention.cu        # Fused attention (Q·K^T → softmax → ·V)
├── bindings.cpp            # PyTorch C++ extension bindings (you may edit)
├── compile.py              # Compiles kernels/ into a Python module
├── inject.py               # Monkey-patches kernels into HF model
├── bench.py                # Benchmarks speed + correctness
├── config.py               # Configuration (model, prompts, tolerances)
└── workspace/              # Build artifacts, logs, results
```

## Rules

1. **Only edit files in `kernels/` and `bindings.cpp`.**
   Everything else is the evaluation harness and must not be modified.

2. **Do NOT rename functions.**
   The host wrapper functions (`agent_rmsnorm`, `agent_attention`, `agent_fused_mlp`,
   `agent_rotary_embedding`) MUST keep their exact names and signatures.
   The evaluation harness links against these names. Renaming them will cause injection
   to silently fail and your optimization will not be measured.

3. **One focused change per experiment.**
   Do NOT combine multiple unrelated optimizations in one edit. You need to know
   what caused the improvement or regression. Examples of a single focused change:
   - Change thread block size from 256 to 512
   - Add float4 vectorized loads to one kernel
   - Switch from `sinf`/`cosf` to `__sincosf`
   - Add shared memory tiling to one stage

4. **Correctness is mandatory.**
   If `CORRECTNESS=FAIL`, you MUST revert immediately. No exceptions.

5. **Benchmark after EVERY change.**
   Never make multiple edits without benchmarking between them. If compilation
   fails, fix or revert before making more changes.

6. **Keep compilable at all times.**
   If you break compilation, fix it immediately or revert. Do NOT pile more
   changes on top of broken code.

## CUDA Pitfalls — AVOID THESE

These are common errors that will break compilation or produce wrong results:

### Host functions in device code
**`__builtin_prefetch` is a HOST function.** You CANNOT call it from a `__global__` or
`__device__` function. NVCC will reject it. If you want prefetching in CUDA, use:
- Shared memory staging instead of prefetch
- `__ldg()` for read-only cache hints
- `cp.async` (SM80+) for async global→shared copies

### float4 alignment
`reinterpret_cast<float4*>(ptr)` requires 16-byte aligned pointers. Half-precision
(`__half`) data is 2 bytes per element, not 4. Do NOT cast `__half*` to `float4*`.
For fp16 vectorization, use `__half2` instead.

### Attention Q/K shape mismatch
During autoregressive generation with KV cache, Q has `seq_len=1` (the new token) while K
and V have the **full accumulated sequence length**. The starter attention kernel handles this
with separate `q_len` and `kv_len` parameters. **Do NOT collapse these into a single `seq_len`.**
If your kernel assumes `Q.size(2) == K.size(2)`, it will compute wrong strides for K/V and
cause an illegal memory access during generation. Always use separate dimensions:
- `q_len = Q.size(2)` for Q strides and grid dimensions
- `kv_len = K.size(2)` for K/V strides, score arrays, and iteration bounds

### Shared memory limits
- H100: 228 KB per SM (configurable), default ~48 KB per block
- Do NOT allocate `seq_len * sizeof(float)` in shared memory for seq_len > 12000
- Use tiling: process data in fixed-size tiles (e.g., TILE_SIZE=128)

### Thread count and register pressure
- Block sizes > 512 cause register spilling → performance collapse
- Start with 256 threads, only increase if occupancy analysis justifies it
- Use `__launch_bounds__(maxThreads)` to help the compiler

### Other common errors
- `atomicAdd` on `__half` requires SM60+ and special overloads
- `__syncthreads()` inside divergent branches → deadlock
- Writing to `const __restrict__` pointers → undefined behavior
- Missing `__syncthreads()` between shared memory write and read → race condition

## Optimization Loop — MANDATORY WORKFLOW

**CRITICAL: You MUST run the benchmark after EVERY edit. No exceptions.**
Making multiple untested edits is the worst thing you can do — you will waste your entire
time budget with broken kernels and no way to know what went wrong. ONE edit, ONE benchmark.

Each cycle should take **~90 seconds** (compile + benchmark). If a benchmark hangs for
> 3 minutes, kill it and revert.

### Step 1: Run the benchmark on the UNMODIFIED starter kernels FIRST

Before making any changes, verify the benchmark works:
```bash
bash bench.sh > workspace/exp0_baseline.log 2>&1
grep "COMPILE_STATUS\|BASELINE_TPS\|AGENT_TPS\|SPEEDUP\|CORRECTNESS" workspace/exp0_baseline.log
```
You should see `COMPILE_STATUS=PASS`, `CORRECTNESS=PASS`, and `SPEEDUP≈1.0` (identical kernels).
**If this fails, DO NOT proceed.** Debug the benchmark issue first.

### Step 2: Edit ONE kernel

Pick ONE kernel and ONE optimization. Make a SMALL, focused change to ONE `.cu` file.
Before saving, verify:
- Does this compile? (No host functions in device code, correct types, etc.)
- Does this change the mathematical result? (If yes, it will fail correctness.)
- Am I changing function signatures? (If yes, STOP — don't do that.)

Prioritize by expected impact:
- **Tier 1 — Block size tuning**: Adjust thread counts, grid dimensions. Low risk.
- **Tier 2 — Memory optimization**: Coalesced access, shared memory tiling. Moderate risk.
- **Tier 3 — Compute optimization**: `__fmaf_rn`, fast math intrinsics. Low risk.
- **Tier 4 — Algorithmic**: Fuse operations, persistent kernels. Higher risk.

### Step 3: Benchmark IMMEDIATELY

```bash
bash bench.sh > workspace/expN_run.log 2>&1
grep "COMPILE_STATUS\|BASELINE_TPS\|AGENT_TPS\|SPEEDUP\|KERNEL_" workspace/expN_run.log
```

**You MUST see actual benchmark numbers before moving on.** If the grep returns nothing
or shows an error, read the log (`tail -50 workspace/expN_run.log`) and fix the problem.

### Step 4: Decide based on results

| Condition | Action |
|-----------|--------|
| **Benchmark didn't run** | Fix bench.sh issue. Do NOT make more edits until benchmarking works. |
| `COMPILE_STATUS=FAIL` | Read error, fix or `git checkout -- kernels/`. Do NOT count as experiment. |
| `SPEEDUP > 1.0` | **KEEP**: `git add -A && git commit -m "exp N: <description> SPEEDUP=X.XXx"` |
| `SPEEDUP <= 1.0` | **REVERT**: `git checkout -- kernels/` |

### Step 5: Log and repeat

```bash
echo -e "N\t<kernel>\t<speedup>\t<correctness>\t<description>" >> workspace/results.tsv
```

Then go back to Step 2. **NEVER skip Step 3.** An untested edit is a wasted edit.

### 6. Handle failures
- **Compilation error**: Read the last 50 lines of `workspace/run.log`. Fix the specific error or revert.
- **Same error 3 times**: Stop trying that approach. Try something completely different.
- **CUDA runtime error**: Revert immediately. These indicate memory corruption or illegal access.
- **Hung benchmark (>3 min)**: Kill it (`pkill -f bench.py`), revert, move on.

## Key Metrics

| Metric | Meaning |
|--------|---------|
| `BASELINE_TPS` | Tokens/sec with standard PyTorch ops |
| `AGENT_TPS` | Tokens/sec with your optimized kernels |
| `SPEEDUP` | `AGENT_TPS / BASELINE_TPS` |
| `CORRECTNESS` | PASS if logits match within tolerance |
| `MAX_ABS_DIFF` | Largest absolute logit deviation |

## Kernel Optimization Tips

### RMSNorm (`rmsnorm.cu`)
- Memory-bound: focus on vectorized loads, warp-level reductions
- Fuse the normalize + scale into one pass
- Use `__shfl_xor_sync` for faster warp reductions
- float4 vectorization works here IF hidden_size is divisible by 4

### Rotary Embedding (`rotary_embedding.cu`)
- Memory-bound: batch pairs, use vectorized loads
- Precompute sin/cos in shared memory for the block
- Use `__sincosf` instead of separate `sinf`/`cosf`

### Fused MLP (`fused_mlp.cu`)
- Compute-bound: the naive kernel does element-wise dot products
- Use shared memory tiling (like GEMM kernels)
- Consider splitting into tiled matmul + fused activation
- For fp16: use `__half2` arithmetic, NOT float4 casts on half pointers

### Attention (`attention.cu`)
- Most impactful kernel to optimize
- **CRITICAL**: The kernel receives Q `[B,H,q_len,D]` and K/V `[B,H,kv_len,D]` where
  `q_len != kv_len` during generation (KV cache). Keep separate `q_len`/`kv_len` variables.
  Do NOT simplify to a single `seq_len` — this causes illegal memory access at runtime.
- Flash Attention pattern: tile Q, K, V in SRAM (fixed tile size, NOT seq_len)
- Avoid materializing the full N×N attention matrix
- Fuse softmax into the GEMM loop
- Use `__fmaf_rn` for dot products

## Experiment Strategy

| Phase | Experiments | Approach |
|-------|-------------|----------|
| Early (0-3) | Block size tuning, simple vectorization | Low risk, quick wins |
| Mid (3-7) | Memory optimization, shared memory tiling | Moderate risk, bigger gains |
| Late (7+) | Algorithmic changes, kernel fusion | Higher risk, biggest potential |
| Plateau | Try a different kernel instead | Don't waste time on diminishing returns |

If you've tried 3 changes to one kernel with no improvement, move to a different kernel.

## Time Management

- You have a fixed wall-clock budget (see session prompt for exact time)
- Each experiment cycle should take ~90 seconds (compile + benchmark)
- With 30 minutes, aim for **10-15 experiments**
- Front-load low-risk optimizations (block size, vectorization)
- Save risky algorithmic changes for later when you have a solid baseline to fall back to
- **Always keep a working, passing state.** Speed gains mean nothing if the final state doesn't compile.
