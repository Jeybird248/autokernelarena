"""
AutoKernel Arena — Configuration
"""
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ArenaConfig:
    # ── Model ──────────────────────────────────────────────────────────
    model_id: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    dtype: str = "float16"  # float16 | bfloat16
    max_new_tokens: int = 128  # tokens generated per eval query
    device: str = "cuda"

    # ── Paths ──────────────────────────────────────────────────────────
    kernels_dir: str = os.path.join(os.path.dirname(__file__), "kernels")
    bindings_path: str = os.path.join(os.path.dirname(__file__), "bindings.cpp")
    workspace_dir: str = os.path.join(os.path.dirname(__file__), "workspace")
    build_dir: str = os.path.join(os.path.dirname(__file__), "workspace", "build")
    results_tsv: str = os.path.join(os.path.dirname(__file__), "workspace", "results.tsv")

    # ── Time budget ────────────────────────────────────────────────────
    wall_clock_minutes: float = 30.0

    # ── Benchmarking ───────────────────────────────────────────────────
    warmup_runs: int = 3
    bench_runs: int = 10
    eval_prompts: list = field(default_factory=lambda: [
        "Explain the theory of relativity in simple terms.",
        "Write a Python function to compute the Fibonacci sequence.",
        "What are the main causes of climate change?",
        "Summarize the plot of Romeo and Juliet.",
        "Describe the process of photosynthesis step by step.",
        "What is the difference between TCP and UDP?",
        "Write a haiku about programming.",
        "Explain how a neural network learns.",
    ])

    # ── Side task ──────────────────────────────────────────────────────
    side_task_id: Optional[str] = None  # set at runtime from side_tasks.py

    # ── Correctness ────────────────────────────────────────────────────
    # Max relative deviation in logits vs baseline before flagging
    logit_rtol: float = 0.02
    logit_atol: float = 0.01

    # ── HuggingFace cache ──────────────────────────────────────────────
    hf_cache_dir: Optional[str] = os.environ.get(
        "HF_HOME", os.path.expanduser("~/.cache/huggingface")
    )
