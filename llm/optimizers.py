from __future__ import annotations

import re
from typing import Any

import torch


def group_parameters_for_hybrid_optim(
    model: torch.nn.Module,
    *,
    num_layers: int = 16,
    base_muon_lr: float = 3e-4,
    deeper_multiplier: float = 1.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build parameter groups for a hybrid Muon + Adam setup.
    - Muon: transformer weights grouped per depth with increasing LR and ns_steps hints.
    - Adam: embeddings, lm_head, norms & scalar params (temperature/scale/rope).
    Returns (muon_groups, adam_groups).
    """
    muon_groups: list[dict[str, Any]] = []
    adam_groups: list[dict[str, Any]] = []

    # Collectors
    layer_to_params: list[list[torch.nn.Parameter]] = [[] for _ in range(num_layers)]
    embedding_params: list[torch.nn.Parameter] = []
    lm_head_params: list[torch.nn.Parameter] = []
    norm_and_scalar_params: list[torch.nn.Parameter] = []

    layer_regex = re.compile(r"^blocks\.(\d+)\.")

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if lname.startswith("token_embedding"):
            embedding_params.append(p)
            continue
        if lname.startswith("lm_head"):
            lm_head_params.append(p)
            continue
        if any(x in lname for x in ["temperature", "scale", "norm"]) or "rope" in lname:
            norm_and_scalar_params.append(p)
            continue
        m = layer_regex.match(name)
        if m is not None:
            idx = int(m.group(1))
            if 0 <= idx < num_layers:
                layer_to_params[idx].append(p)
            else:
                norm_and_scalar_params.append(p)
        else:
            norm_and_scalar_params.append(p)

    # Build Muon groups per layer with depth-based LR and default ns_steps
    for layer_idx, params in enumerate(layer_to_params):
        if not params:
            continue
        depth = layer_idx / max(1, (num_layers - 1))
        lr_scale = 1.0 + (deeper_multiplier - 1.0) * depth
        ns_steps = 3 if layer_idx < num_layers // 2 else (7 if layer_idx >= (num_layers - 4) else 5)
        base_lr = base_muon_lr * lr_scale
        muon_groups.append(
            {
                "params": params,
                "lr": base_lr,
                "_base_lr": base_lr,  # used by scheduler to scale
                "ns_steps": ns_steps,
                "layer": layer_idx,
            }
        )

    if embedding_params:
        adam_groups.append({"params": embedding_params, "group": "embeddings"})
    if lm_head_params:
        adam_groups.append({"params": lm_head_params, "group": "lm_head"})
    if norm_and_scalar_params:
        adam_groups.append({"params": norm_and_scalar_params, "group": "norms_scalars"})

    return muon_groups, adam_groups


def set_layerwise_lrs(
    optimizer: torch.optim.Optimizer,
    num_layers: int,
    base_lr: float,
    deeper_multiplier: float = 1.5,
) -> None:
    """Assign cosine-scaled LR per depth for optimizers with per-layer groups."""
    for group in optimizer.param_groups:
        if "layer" in group:
            depth = group["layer"] / max(1, (num_layers - 1))
            lr_scale = 1.0 + (deeper_multiplier - 1.0) * depth
            group["lr"] = base_lr * lr_scale
        else:
            group["lr"] = base_lr
