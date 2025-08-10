from __future__ import annotations

import math

import torch

from llm.model import GatedUNetTransformer
from llm.optimizers import group_parameters_for_hybrid_optim, set_layerwise_lrs


def test_group_parameters_for_hybrid_optim_structure() -> None:
    # Build a small model; we only inspect parameter names and grouping
    model = GatedUNetTransformer(num_layers=16, num_heads=4, hidden_size=64, ffn_hidden_size=128, max_seq_len=16)

    muon_groups, adam_groups = group_parameters_for_hybrid_optim(model, num_layers=16, base_muon_lr=3e-4, deeper_multiplier=1.5)

    # Expect one muon group per layer that has parameters (all 16)
    assert len(muon_groups) == 16

    # Ensure each muon group has required fields and increasing lr with depth
    lrs = []
    for idx, g in enumerate(muon_groups):
        assert g.get("layer") == idx
        assert "params" in g and isinstance(g["params"], list) and len(g["params"]) > 0
        assert "lr" in g and "_base_lr" in g and math.isfinite(float(g["lr"]))
        assert g.get("ns_steps") in (3, 5, 7)
        lrs.append(float(g["lr"]))

    # LR should be non-decreasing with depth due to deeper_multiplier > 1
    assert all(lrs[i] <= lrs[i + 1] for i in range(len(lrs) - 1))

    # Adam groups should include embeddings, lm_head, and norms/scalars
    group_names = {g.get("group", "") for g in adam_groups}
    assert {"embeddings", "lm_head", "norms_scalars"}.issubset(group_names)


def test_set_layerwise_lrs_applies_depth_scaling() -> None:
    # Create dummy params grouped with 'layer' keys
    p0 = torch.nn.Parameter(torch.zeros(1))
    p7 = torch.nn.Parameter(torch.zeros(1))
    p15 = torch.nn.Parameter(torch.zeros(1))

    opt = torch.optim.SGD(
        [
            {"params": [p0], "layer": 0},
            {"params": [p7], "layer": 7},
            {"params": [p15], "layer": 15},
        ],
        lr=1e-3,
    )

    base_lr = 1e-3
    set_layerwise_lrs(opt, num_layers=16, base_lr=base_lr, deeper_multiplier=2.0)

    lrs = [g["lr"] for g in opt.param_groups]
    # Expect increasing LR across deeper layers when deeper_multiplier > 1
    assert lrs[0] < lrs[1] < lrs[2]
