from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from llm.model.transformer import HybridUNetTransformer


def build_layerwise_optimizers(model: HybridUNetTransformer) -> dict[str, torch.optim.Optimizer]:
    params_embeddings = list(model.tok_emb.parameters())
    params_lm_head = list(model.lm_head.parameters())
    params_layers_1_8: list[torch.nn.Parameter] = []
    params_layers_9_16: list[torch.nn.Parameter] = []
    blocks_seq: Sequence[nn.Module] = list(model.blocks)
    for i, block in enumerate(blocks_seq):
        if i < 8:
            params_layers_1_8 += list(block.parameters())
        else:
            params_layers_9_16 += list(block.parameters())
    # Include mixers (which hold gate parameters) with upper half
    params_layers_9_16 += list(model.mixers.parameters())

    opt: dict[str, torch.optim.Optimizer] = {
        "embeddings": torch.optim.Adam(params_embeddings, lr=2e-3),
        "layers_1_8": torch.optim.AdamW(params_layers_1_8, lr=8e-4),
        "layers_9_16": torch.optim.AdamW(params_layers_9_16, lr=6e-4),
        "lm_head": torch.optim.Adam(params_lm_head, lr=4e-4),
    }
    return opt
