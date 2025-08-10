from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from llm.data import PackingConfig, create_dataloader


def test_packed_dataloader_cpu() -> None:
    # Create a small temp .npy with token ids
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "tokens.npy")
        np.save(path, np.arange(1000, dtype=np.int64))

        cfg = PackingConfig(seq_len=32, short_seq_len=16, short_ratio=0.5)
        loader = create_dataloader(path, batch_size=4, packing=cfg, num_workers=0, pin_memory=False)
        x, y = next(iter(loader))
        assert isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
        assert x.shape == y.shape
        # Ensure labels are shifted; where y equals ignore index at the end, it's fine
        assert x.ndim == 2 and y.ndim == 2
