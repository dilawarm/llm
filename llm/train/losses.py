from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_entropy_with_label_smoothing(logits: torch.Tensor, targets: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    vocab = logits.size(-1)
    log_probs = F.log_softmax(logits, dim=-1)
    with torch.no_grad():
        true_dist = torch.zeros_like(log_probs)
        true_dist.fill_(smoothing / (vocab - 1))
        true_dist.scatter_(2, targets.unsqueeze(-1), 1.0 - smoothing)
    loss = (-true_dist * log_probs).sum(dim=-1).mean()
    return loss
