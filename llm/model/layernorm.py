from __future__ import annotations

import torch
from torch import nn


class Fp32LayerNorm(nn.LayerNorm):
    """
    LayerNorm that computes in float32 regardless of input dtype.

    Casts input to float32, runs nn.LayerNorm forward, and casts back to the
    input dtype. Keeps parameters in float32 for numerical stability.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        input_dtype = input.dtype
        if input_dtype != torch.float32:
            normalized = super().forward(input.to(torch.float32))
            return normalized.to(input_dtype)
        return super().forward(input)
