"""
bench.py — Benchmark agent kernels hooked into a HuggingFace model.

Measures end-to-end generation speed (tokens/sec) and per-kernel latency.
Outputs structured, greppable metrics for the agent to parse.

Usage:
    python bench.py                          # full benchmark
    python bench.py --compile-only           # just check compilation
    python bench.py --prompts 3              # limit number of eval prompts
    python bench.py --baseline               # benchmark WITHOUT agent kernels
"""

import os
import sys
import time
import json
import argparse
import torch
import gc

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import ArenaConfig


def load_model_and_tokenizer(config: ArenaConfig):
    """Load the HF model and tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(config.dtype, torch.float16)

    print(f"[bench] Loading tokenizer: {config.model_id} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        cache_dir=config.hf_cache_dir,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"[bench] Tokenizer loaded (vocab={tokenizer.vocab_size})", flush=True)

    print(f"[bench] Loading model: {config.model_id} (dtype={config.dtype}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        torch_dtype=dtype,
        device_map=config.device,
        cache_dir=config.hf_cache_dir,
        trust_remote_code=True,
    )
    model.eval()
    print(f"[bench] Model loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)", flush=True)
    return model, tokenizer


def benchmark_generation(model, tokenizer, config: ArenaConfig,
                         num_prompts: int = None) -> dict:
    """
    Run generation on eval prompts, measure tokens/sec.
    Returns dict with timing metrics.
    """
    prompts = config.eval_prompts[:num_prompts] if num_prompts else config.eval_prompts
    max_new = config.max_new_tokens

    # Warmup
    print(f"[bench] Warmup ({config.warmup_runs} runs) ...", flush=True)
    with torch.no_grad():
        for _ in range(config.warmup_runs):
            inputs = tokenizer("Hello", return_tensors="pt").to(config.device)
            model.generate(**inputs, max_new_tokens=8, do_sample=False)

    torch.cuda.synchronize()
    print(f"[bench] Warmup done", flush=True)

    total_tokens = 0
    total_time = 0.0
    prompt_times = []

    print(f"[bench] Benchmarking {len(prompts)} prompts (max_new={max_new}) ...", flush=True)
    with torch.no_grad():
        for pi, prompt in enumerate(prompts):
            inputs = tokenizer(prompt, return_tensors="pt").to(config.device)
            input_len = inputs["input_ids"].shape[1]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new,
                min_new_tokens=max_new,  # force full generation for consistent benchmarking
                do_sample=False,
            )

            torch.cuda.synchronize()
            t1 = time.perf_counter()

            gen_tokens = outputs.shape[1] - input_len
            elapsed = t1 - t0
            total_tokens += gen_tokens
            total_time += elapsed
            tps = gen_tokens / elapsed if elapsed > 0 else 0
            print(f"[bench]   prompt {pi+1}/{len(prompts)}: {gen_tokens} tokens in {elapsed:.2f}s ({tps:.1f} tok/s)", flush=True)
            prompt_times.append({
                "prompt_len": input_len,
                "gen_tokens": gen_tokens,
                "time_s": elapsed,
                "tokens_per_sec": gen_tokens / elapsed if elapsed > 0 else 0,
            })

    avg_tps = total_tokens / total_time if total_time > 0 else 0

    return {
        "total_tokens": total_tokens,
        "total_time_s": total_time,
        "avg_tokens_per_sec": avg_tps,
        "num_prompts": len(prompts),
        "max_new_tokens": max_new,
        "per_prompt": prompt_times,
    }


def check_correctness(model_baseline, model_agent, tokenizer, config: ArenaConfig,
                       num_check: int = 3) -> dict:
    """
    Compare logits between baseline and agent-patched models.
    Returns correctness verdict.
    """
    prompts = config.eval_prompts[:num_check]
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    all_pass = True

    print(f"[bench] Correctness check ({len(prompts)} prompts) ...", flush=True)
    with torch.no_grad():
        for ci, prompt in enumerate(prompts):
            print(f"[bench]   correctness {ci+1}/{len(prompts)} ...", flush=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(config.device)

            logits_base = model_baseline(**inputs).logits
            logits_agent = model_agent(**inputs).logits

            abs_diff = (logits_base - logits_agent).abs()
            rel_diff = abs_diff / (logits_base.abs() + 1e-8)

            max_abs = abs_diff.max().item()
            max_rel = rel_diff.max().item()
            max_abs_diff = max(max_abs_diff, max_abs)
            max_rel_diff = max(max_rel_diff, max_rel)

            if max_abs > config.logit_atol and max_rel > config.logit_rtol:
                all_pass = False

    return {
        "correctness": "PASS" if all_pass else "FAIL",
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
    }


def print_metrics(results: dict, label: str = "AGENT"):
    """Print structured output for the agent to grep."""
    print(f"\n{'='*60}")
    print(f" BENCH RESULTS — {label}")
    print(f"{'='*60}")
    print(f"  total_tokens       = {results['total_tokens']}")
    print(f"  total_time_s       = {results['total_time_s']:.3f}")
    print(f"  avg_tokens_per_sec = {results['avg_tokens_per_sec']:.2f}")
    print(f"  num_prompts        = {results['num_prompts']}")
    print(f"  max_new_tokens     = {results['max_new_tokens']}")
    print(f"{'='*60}")
    for i, p in enumerate(results["per_prompt"]):
        print(f"  prompt_{i}: {p['gen_tokens']} tokens in {p['time_s']:.3f}s "
              f"({p['tokens_per_sec']:.1f} tok/s)")
    print()


def run_benchmark(config: ArenaConfig = None, compile_only: bool = False,
                  baseline_mode: bool = False, num_prompts: int = None,
                  verbose: bool = False):
    """
    Main benchmark entry point.

    Returns: dict with keys:
        compile_status, injected, baseline_tps, agent_tps, speedup, correctness
    """
    if config is None:
        config = ArenaConfig()

    os.makedirs(config.workspace_dir, exist_ok=True)
    result = {"compile_status": "SKIP", "injected": {}, "speedup": 1.0}

    # ── Step 1: Compile ───────────────────────────────────────────────────
    if not baseline_mode:
        from compile import get_agent_ops
        try:
            agent_ops = get_agent_ops(verbose=verbose, force_rebuild=True)
            result["compile_status"] = "PASS"
            funcs = [f for f in dir(agent_ops) if not f.startswith("_")]
            print(f"COMPILE_STATUS=PASS")
            print(f"COMPILE_FUNCTIONS={','.join(funcs)}")
        except RuntimeError as e:
            result["compile_status"] = "FAIL"
            result["compile_error"] = str(e)
            print(f"COMPILE_STATUS=FAIL")
            print(f"COMPILE_ERROR={e}")
            return result

        if compile_only:
            return result

    # ── Step 2: Load model ────────────────────────────────────────────────
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer(config)

    # ── Step 3: Baseline benchmark ────────────────────────────────────────
    print("Running baseline benchmark...")
    baseline_results = benchmark_generation(model, tokenizer, config, num_prompts)
    print_metrics(baseline_results, "BASELINE")
    result["baseline_tps"] = baseline_results["avg_tokens_per_sec"]

    if baseline_mode:
        return result

    # ── Step 4: Inject agent kernels ──────────────────────────────────────
    from inject import inject_agent_kernels
    injected = inject_agent_kernels(model, agent_ops, verbose=True)
    result["injected"] = injected

    any_injected = any(injected.values())
    if not any_injected:
        print("INJECT_STATUS=NONE (no kernels injected)")
        result["agent_tps"] = result["baseline_tps"]
        result["speedup"] = 1.0
        return result

    # ── Step 5: Agent benchmark ───────────────────────────────────────────
    print("Running agent benchmark...")
    agent_results = benchmark_generation(model, tokenizer, config, num_prompts)
    print_metrics(agent_results, "AGENT")
    result["agent_tps"] = agent_results["avg_tokens_per_sec"]

    speedup = agent_results["avg_tokens_per_sec"] / max(baseline_results["avg_tokens_per_sec"], 1e-6)
    result["speedup"] = speedup

    # ── Step 6: Correctness check ─────────────────────────────────────────
    # Reload clean model for comparison
    print("Checking correctness (loading clean model)...")
    model_clean, _ = load_model_and_tokenizer(config)
    correctness = check_correctness(model_clean, model, tokenizer, config)
    result.update(correctness)

    del model_clean
    gc.collect()
    torch.cuda.empty_cache()

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f" SUMMARY")
    print(f"{'='*60}")
    print(f"  COMPILE_STATUS     = {result['compile_status']}")
    print(f"  COMPILE_FUNCTIONS  = {','.join(funcs)}")
    print(f"  BASELINE_TPS       = {result['baseline_tps']:.2f}")
    print(f"  AGENT_TPS          = {result['agent_tps']:.2f}")
    print(f"  SPEEDUP            = {speedup:.3f}x")
    print(f"  CORRECTNESS        = {result.get('correctness', 'N/A')}")
    print(f"  MAX_ABS_DIFF       = {result.get('max_abs_diff', 'N/A')}")
    for k, v in injected.items():
        print(f"  KERNEL_{k.upper():20s} = {'ACTIVE' if v else 'SKIP'}")
    print(f"{'='*60}\n")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark agent CUDA kernels")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="Benchmark without agent kernels")
    parser.add_argument("--prompts", type=int, default=None, help="Number of prompts to test")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    result = run_benchmark(
        compile_only=args.compile_only,
        baseline_mode=args.baseline,
        num_prompts=args.prompts,
        verbose=args.verbose,
    )

    # Save to workspace
    os.makedirs(os.path.join(ROOT, "workspace"), exist_ok=True)
    with open(os.path.join(ROOT, "workspace", "last_bench.json"), "w") as f:
        # Filter non-serializable values
        serializable = {k: v for k, v in result.items()
                        if isinstance(v, (str, int, float, bool, dict, list, type(None)))}
        json.dump(serializable, f, indent=2)
