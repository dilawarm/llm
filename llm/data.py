from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset


@dataclass
class PackingConfig:
    seq_len: int = 512
    short_seq_len: int = 768
    short_ratio: float = 0.2  # 20% at 768 tokens, 80% at 512


class NPYPackedDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """
    Packs variable-length token sequences (synthetic from a flat token array) into fixed windows.
    For pre-tokenized flat arrays, we simulate sequence boundaries with random lengths to increase variety,
    while ensuring efficient packing without excessive padding.
    """

    def __init__(self, npy_file: str, packing: PackingConfig, seed: int = 1337) -> None:
        super().__init__()
        self.npy_file = npy_file
        self.packing = packing
        self.seed = seed

        if not os.path.exists(npy_file):
            raise FileNotFoundError(f"Dataset file not found: {npy_file}")

        # Memory-map to avoid host RAM spikes
        self.tokens = np.load(npy_file, mmap_mode="r")
        if self.tokens.ndim != 1:
            self.tokens = self.tokens.reshape(-1)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        rng = np.random.RandomState(self.seed + (os.getpid() if hasattr(os, "getpid") else 0))
        idx = rng.randint(0, max(1, len(self.tokens) - self.packing.seq_len - 1))

        while True:
            use_long = rng.rand() < self.packing.short_ratio
            target_len = self.packing.short_seq_len if use_long else self.packing.seq_len
            if idx + target_len + 1 >= len(self.tokens):
                idx = 0
            seq = self.tokens[idx : idx + target_len + 1].astype(np.int64)
            idx += target_len
            # teacher-forcing next-token prediction: inputs are[:-1], targets are[1:]
            x = torch.from_numpy(seq[:-1].copy())
            y = torch.from_numpy(seq[1:].copy())
            yield x, y


def _collate_pad_ignore(batch: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int = 0, ignore_index: int = -100) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length (x,y) to max length in batch; pad x with pad_id, y with ignore_index."""
    max_len = max(x.shape[0] for x, _ in batch)
    bx: list[torch.Tensor] = []
    by: list[torch.Tensor] = []
    for x, y in batch:
        pad_x = max_len - x.shape[0]
        pad_y = max_len - y.shape[0]
        if pad_x > 0:
            x = torch.cat([x, torch.full((pad_x,), pad_id, dtype=x.dtype)])
        if pad_y > 0:
            y = torch.cat([y, torch.full((pad_y,), ignore_index, dtype=y.dtype)])
        bx.append(x)
        by.append(y)
    return torch.stack(bx, dim=0), torch.stack(by, dim=0)


def create_dataloader(
    npy_file: str,
    batch_size: int,
    packing: PackingConfig,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    dataset = NPYPackedDataset(npy_file, packing)
    prefetch = 2 if num_workers > 0 else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch,
        drop_last=True,
        collate_fn=_collate_pad_ignore,
    )
