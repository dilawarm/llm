from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from llm.tokenization.bpe_tokenizer import Tokenizer

from .pipeline import pack_token_ids


def tokenize_and_pack_to_npy(
    text_files: Iterable[str],
    tokenizer: Tokenizer,
    sequence_length: int,
    output_dir: str,
) -> list[str]:
    """
    Tokenize newline-delimited .txt files to fixed-length sequences and save as .npy files.

    - Processes each input file independently
    - Packs into [num_rows, sequence_length]
    - Saves one `.npy` file per input file using its stem name

    Returns list of written `.npy` file paths.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for fp in text_files:
        token_stream: list[int] = []
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line_s = line.strip()
                if not line_s:
                    continue
                token_stream.extend(tokenizer.encode(line_s))

        if not token_stream:
            continue

        packed = pack_token_ids(token_stream, sequence_length=sequence_length)
        if packed.numel() == 0:
            continue

        arr = packed.cpu().numpy().astype(np.int64, copy=False)
        out_path = out / (Path(fp).stem + ".npy")
        np.save(out_path, arr)
        written.append(str(out_path))

    return written
