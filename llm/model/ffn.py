from __future__ import annotations

import torch
from torch import nn


class SquaredReLUFFN(nn.Module):
    def __init__(self, d_model: int, expansion: float) -> None:
        super().__init__()
        hidden = int(d_model * expansion)
        self.w1 = nn.Linear(d_model, hidden)
        self.w2 = nn.Linear(hidden, d_model)
        # Learned exponent per layer
        self.alpha = nn.Parameter(torch.tensor(2.0))

        nn.init.xavier_uniform_(self.w1.weight)
        nn.init.xavier_uniform_(self.w2.weight)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w1(x)
        x = torch.relu(x)
        # Clamp alpha for numerical stability during tests
        alpha = torch.clamp(self.alpha, 0.5, 4.0)
        x = torch.pow(x + 1e-6, alpha)
        x = self.w2(x)
        return x
