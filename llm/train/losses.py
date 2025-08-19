from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_entropy_with_label_smoothing(logits: torch.Tensor, targets: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    """
    Numerically stable, memory-efficient CE with optional label smoothing.

    Avoids constructing a dense target distribution to reduce memory footprint.
    Matches torch.nn.functional.cross_entropy(..., label_smoothing=smoothing).
    """
    if smoothing <= 0.0:
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    # Compute log-probabilities
    log_probs = F.log_softmax(logits, dim=-1)
    # Mean negative log-likelihood of the true class
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    # Mean negative log-probability over all classes
    mean_logprob = -log_probs.mean(dim=-1)

    loss = (1.0 - smoothing) * nll + smoothing * mean_logprob
    return loss.mean()
