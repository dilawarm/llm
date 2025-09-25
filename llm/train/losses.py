from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_entropy_with_label_smoothing(logits: torch.Tensor, targets: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    """
    Numerically stable, memory-efficient CE with optional label smoothing.

    Avoids constructing a dense target distribution to reduce memory footprint.
    Matches torch.nn.functional.cross_entropy(..., label_smoothing=smoothing).
    """
    return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), label_smoothing=smoothing)
