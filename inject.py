"""
inject.py — Monkey-patch agent-compiled CUDA kernels into a HuggingFace model.

Traverses the model's layers and replaces standard PyTorch operations with
the agent's compiled CUDA kernels where available.

Each replacement is guarded: if a kernel wasn't compiled or doesn't exist
in the agent_ops module, the original operation is left untouched.
"""

import torch
import types
import traceback
from typing import Optional


def _has(agent_ops, name: str) -> bool:
    return hasattr(agent_ops, name)


def inject_agent_kernels(model, agent_ops, verbose: bool = False) -> dict:
    """
    Replace model operations with agent kernels.

    Returns a dict summarising what was injected:
        {"rmsnorm": True, "rotary_embedding": False, ...}
    """
    injected = {
        "rmsnorm": False,
        "rotary_embedding": False,
        "fused_mlp": False,
        "softmax": False,
        "attention": False,
    }

    # ── Detect model architecture ─────────────────────────────────────────
    # Support LLaMA / Mistral / TinyLlama style models
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
    else:
        if verbose:
            print("INJECT: Unknown model architecture, skipping injection")
        return injected

    for i, layer in enumerate(layers):
        # ── RMSNorm ───────────────────────────────────────────────────────
        if _has(agent_ops, "rmsnorm"):
            for norm_name in ["input_layernorm", "post_attention_layernorm"]:
                norm = getattr(layer, norm_name, None)
                if norm is not None and hasattr(norm, "weight"):
                    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
                    weight = norm.weight

                    def make_rmsnorm_fn(w, e, ops):
                        def fn(hidden_states):
                            orig_shape = hidden_states.shape
                            flat = hidden_states.view(-1, orig_shape[-1])
                            out = ops.rmsnorm(flat, w, float(e))
                            return out.view(orig_shape)
                        return fn

                    norm.forward = make_rmsnorm_fn(weight, eps, agent_ops)
                    injected["rmsnorm"] = True

        # ── Fused MLP ────────────────────────────────────────────────────
        if _has(agent_ops, "fused_mlp"):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                gate_proj = getattr(mlp, "gate_proj", None)
                up_proj = getattr(mlp, "up_proj", None)
                down_proj = getattr(mlp, "down_proj", None)

                if gate_proj is not None and up_proj is not None and down_proj is not None:
                    def make_mlp_fn(gp, up, dp, ops):
                        def fn(x):
                            orig_shape = x.shape
                            flat = x.view(-1, orig_shape[-1])
                            fused = ops.fused_mlp(flat, gp.weight, up.weight)
                            # Apply down projection with standard matmul
                            out = torch.nn.functional.linear(fused, dp.weight)
                            return out.view(*orig_shape[:-1], -1)
                        return fn

                    mlp.forward = make_mlp_fn(gate_proj, up_proj, down_proj, agent_ops)
                    injected["fused_mlp"] = True

        # ── Softmax (in attention) ────────────────────────────────────────
        # Softmax injection is handled at the attention level, not standalone.

        # ── Attention ─────────────────────────────────────────────────────
        if _has(agent_ops, "attention"):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                # We inject a custom scaled_dot_product that uses agent's kernel
                original_forward = attn.forward

                def make_attn_fn(attn_module, ops, orig_forward):
                    def fn(*args, **kwargs):
                        # We patch torch.nn.functional.scaled_dot_product_attention
                        # for the duration of this forward call
                        import torch.nn.functional as F
                        original_sdpa = F.scaled_dot_product_attention

                        def agent_sdpa(query, key, value, attn_mask=None,
                                       dropout_p=0.0, is_causal=False, scale=None,
                                       **kwargs):
                            # Use agent's fused attention (supports GQA)
                            try:
                                q = query.contiguous()
                                k = key.contiguous()
                                v = value.contiguous()
                                return ops.attention(q, k, v, is_causal)
                            except Exception:
                                return original_sdpa(query, key, value,
                                                     attn_mask=attn_mask,
                                                     dropout_p=dropout_p,
                                                     is_causal=is_causal,
                                                     scale=scale,
                                                     **kwargs)

                        F.scaled_dot_product_attention = agent_sdpa
                        try:
                            result = orig_forward(*args, **kwargs)
                        finally:
                            F.scaled_dot_product_attention = original_sdpa
                        return result
                    return fn

                attn.forward = make_attn_fn(attn, agent_ops, original_forward)
                injected["attention"] = True

        # ── Rotary Embedding ──────────────────────────────────────────────
        if _has(agent_ops, "rotary_embedding"):
            rotary = getattr(layer, "self_attn", None)
            if rotary is not None:
                rotary_emb = getattr(rotary, "rotary_emb", None)
                if rotary_emb is not None:
                    base = getattr(rotary_emb, "base", 10000.0)

                    def make_rope_fn(ops, rope_base):
                        def apply_rotary(x, positions):
                            return ops.rotary_embedding(x, positions, float(rope_base))
                        return apply_rotary

                    # Store as attribute for the attention layer to use
                    rotary._agent_apply_rotary = make_rope_fn(agent_ops, base)
                    injected["rotary_embedding"] = True

    if verbose:
        for k, v in injected.items():
            status = "INJECTED" if v else "SKIPPED"
            print(f"INJECT: {k:25s} {status}")

    return injected


def restore_model(model):
    """
    Reload the model from scratch to remove all monkey-patches.
    This is the cleanest way — rather than trying to undo patches.
    """
    # Caller should just reload the model
    pass
