from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tokenizer import TokenizerProtocol

import torch
from torch.utils.data import DataLoader, Dataset


def pack_token_ids(token_ids: Sequence[int], sequence_length: int) -> torch.Tensor:
    """
    Pack a flat stream of token ids into rows of fixed length.

    Truncates the tail that does not fill a full sequence.
    """
    total = len(token_ids)
    n_rows = total // sequence_length
    trimmed = token_ids[: n_rows * sequence_length]
    tensor = torch.tensor(trimmed, dtype=torch.long)
    return tensor.view(n_rows, sequence_length)


class OpenWebTextDataset(Dataset[torch.Tensor]):
    def __init__(self, files: list[str], tokenizer: TokenizerProtocol, sequence_length: int) -> None:
        self.files = files
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length

        # Load and tokenize upfront for the CI-scale tests
        tokens: list[int] = []
        for path in files:
            with open(path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip():
                        tokens.extend(self.tokenizer.encode(line.strip()))

        self.data = pack_token_ids(tokens, sequence_length)

    def __len__(self) -> int:
        """Number of packed sequences."""
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Return one packed sequence."""
        return self.data[idx]


def build_dataloader(
    dataset: Dataset[torch.Tensor],
    batch_size: int,
    num_workers: int = 2,
    prefetch_batches: int = 3,
    shuffle: bool = True,
    pin_memory: bool = True,
) -> DataLoader[torch.Tensor]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        prefetch_factor=prefetch_batches,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        drop_last=True,
    )
    # Attach attribute for tests to introspect
    setattr(loader, "_prefetch_factor", prefetch_batches)
    return loader
