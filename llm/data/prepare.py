from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch

from .pipeline import pack_token_ids
from .tokenizer import TokenizerProtocol


def tokenize_and_pack_to_shards(
    text_files: Iterable[str],
    tokenizer: TokenizerProtocol,
    sequence_length: int,
    output_dir: str,
    shard_rows: int = 65536,
) -> list[str]:
    """
    Tokenize newline-delimited .txt files and write packed tensors to shard files.

    - Concatenates token streams across all input files
    - Packs into [num_rows, sequence_length]
    - Slices into shards with `shard_rows` rows each and saves each shard as a .pt file

    Returns a list of shard file paths in write order.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Tokenize all text lines
    token_stream: list[int] = []
    for fp in text_files:
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line_s = line.strip()
                if not line_s:
                    continue
                token_stream.extend(tokenizer.encode(line_s))

    if not token_stream:
        return []

    packed = pack_token_ids(token_stream, sequence_length=sequence_length)
    num_rows = packed.shape[0]
    if num_rows == 0:
        return []

    shard_paths: list[str] = []
    start = 0
    shard_idx = 0
    while start < num_rows:
        end = min(start + shard_rows, num_rows)
        # Important: materialize a contiguous tensor so saving does not serialize the
        # entire base storage of the original packed tensor. Saving a view can cause
        # massive files because the underlying storage spans the whole dataset.
        shard = packed[start:end].contiguous()
        shard_path = out / f"shard_{shard_idx:05d}.pt"
        torch.save(shard, shard_path)
        shard_paths.append(str(shard_path))
        shard_idx += 1
        start = end

    return shard_paths
