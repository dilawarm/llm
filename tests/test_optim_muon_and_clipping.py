from __future__ import annotations

import pytest
import torch

from llm.model.transformer import HybridUNetTransformer
from llm.train.optim import (
    CosineWithWarmup,
    PerLayerClipper,
    build_advanced_optimizer,
)


def _tiny_model() -> HybridUNetTransformer:
    return HybridUNetTransformer(vocab_size=2048, d_model=128, n_heads=4, n_layers=16, seq_len=64)


def _has_muon() -> bool:
    try:
        import muon  # type: ignore  # noqa: F401, PLC0415

        return True
    except Exception:
        return False


def test_build_advanced_optimizer_muon_or_fallback() -> None:
    model = _tiny_model()

    opt, meta = build_advanced_optimizer(model, use_muon_preferred=True)

    # Meta should describe groups and their intended roles
    assert {"embeddings", "layers_1_8", "layers_9_16", "lm_head", "others"}.issuperset(meta.keys())

    # Validate learning rates by group name
    group_lrs: dict[str, float] = {g.get("name", str(i)): g["lr"] for i, g in enumerate(opt.param_groups)}  # type: ignore[index]
    assert any(abs(lr - 8e-4) < 1e-9 for lr in group_lrs.values())  # layers 1-8 Muon
    assert any(abs(lr - 6e-4) < 1e-9 for lr in group_lrs.values())  # layers 9-16 Muon
    assert any(abs(lr - 2e-3) < 1e-9 for lr in group_lrs.values())  # embeddings AdamW
    assert any(abs(lr - 4e-4) < 1e-9 for lr in group_lrs.values())  # lm_head AdamW

    # If Muon is available, ensure at least one param group is flagged for Muon
    has_muon = _has_muon()
    if has_muon:
        assert any(g.get("use_muon", False) for g in opt.param_groups)  # type: ignore[union-attr]
    else:
        # Fallback should not set use_muon flags
        assert not any(g.get("use_muon", False) for g in opt.param_groups)  # type: ignore[union-attr]


def test_scheduler_warmup_and_cosine_decay() -> None:
    model = _tiny_model()
    opt, _ = build_advanced_optimizer(model, use_muon_preferred=False)

    # Record initial lrs per group
    base_lrs = [g["lr"] for g in opt.param_groups]
    total_steps = 100
    warmup = 10
    sched = CosineWithWarmup(optimizer=opt, warmup_steps=warmup, total_steps=total_steps)

    # During warmup, lrs increase linearly up to base lr
    sched.step()  # step 1
    lrs_step1 = [g["lr"] for g in opt.param_groups]
    for lr, base in zip(lrs_step1, base_lrs, strict=True):
        assert lr == pytest.approx(base * (1 / warmup))

    # After warmup, ensure cosine decay reduces some lrs below base
    for _ in range(total_steps - warmup):
        sched.step()
    final_lrs = [g["lr"] for g in opt.param_groups]
    for lr, base in zip(final_lrs, base_lrs, strict=True):
        assert lr < base


def test_per_layer_gradient_clipping_effectiveness() -> None:
    torch.manual_seed(123)
    model = _tiny_model()
    # Create fake grads
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p) * 1e3  # very large gradients

    clipper = PerLayerClipper(max_norm=0.5)
    norms = clipper.clip(model)

    # Ensure each recorded module norm is at most max_norm (within tolerance)
    assert norms, "No norms recorded; expected at least embeddings/layers/lm_head"
    for mod_name, norm in norms.items():
        assert norm <= 0.55, f"{mod_name} norm not clipped: {norm}"
