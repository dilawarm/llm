from __future__ import annotations

import os
import tempfile

import numpy as np

from llm.data import NPYPackedDataset, PackingConfig


def test_packing_shapes_and_ratios() -> None:
    # Create a temporary npy of random tokens
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tokens.npy")
        np.save(path, np.random.randint(0, 128, size=(10000,), dtype=np.int64))

        packing = PackingConfig(seq_len=512, short_seq_len=768, short_ratio=0.2)
        ds = NPYPackedDataset(path, packing)
        it = iter(ds)
        lens = []
        for _ in range(100):
            x, y = next(it)
            assert x.shape[0] in (512, 768)
            assert y.shape[0] == x.shape[0]
            lens.append(int(x.shape[0]))
        long = sum(1 for x in lens if x == 768)
        ratio = long / len(lens)
        # Allow some randomness tolerance
        assert 0.05 < ratio < 0.5
