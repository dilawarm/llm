from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from llm.data.pipeline import pack_token_ids
from llm.tokenization.bpe_tokenizer import Tokenizer


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_openwebtext_tokenizer() -> Tokenizer:
    root = _project_root()
    vocab_path = root / "output" / "openwebtext_vocab.json"
    merges_path = root / "output" / "openwebtext_merges.pkl"
    if not vocab_path.exists() or not merges_path.exists():
        raise FileNotFoundError("OpenWebText vocab/merges not found in output/. Run training first.")
    # Include special token used during training
    return Tokenizer.from_files(str(vocab_path), str(merges_path), special_tokens=["<|endoftext|>"])


def _limited_lines(filepath: Path, limit_bytes: int | None) -> Iterable[str]:
    if limit_bytes is None:
        with open(filepath, encoding="utf-8", errors="ignore") as f:
            for line in f:
                yield line
        return

    consumed = 0
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        for line in f:
            b = line.encode("utf-8", errors="ignore")
            if consumed + len(b) > int(limit_bytes):
                # Emit a truncated final line if nothing has been yielded yet
                if consumed == 0 and limit_bytes > 0:
                    head = b[: int(limit_bytes)]
                    try:
                        yield head.decode("utf-8", errors="ignore")
                    except Exception:
                        pass
                break
            consumed += len(b)
            yield line


def _encode_file_to_npy(
    filepath: Path,
    tokenizer: Tokenizer,
    sequence_length: int,
    output_path: Path,
    limit_bytes: int | None = None,
) -> str | None:
    lines = _limited_lines(filepath, limit_bytes)

    # Stream token ids using Tokenizer.encode_iterable to reduce memory
    token_ids: list[int] = list(tokenizer.encode_iterable(lines))
    if not token_ids:
        return None

    packed = pack_token_ids(token_ids, sequence_length=sequence_length)
    if packed.numel() == 0:
        return None

    arr = packed.cpu().numpy().astype(np.int64, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, arr)
    return str(output_path)


def encode_openwebtext_to_npy(
    output_dir: str,
    sequence_length: int,
    limit_bytes: int | None = None,
) -> dict[str, list[str]]:
    """
    Encode OWT train/valid into .npy arrays using the trained BPE tokenizer.

    Args:
        output_dir: Directory where `train/` and `valid/` subdirs and npy files are written
        sequence_length: Sequence length for packing token ids
        limit_bytes: If provided, only read approximately this many bytes per txt file for speed

    Returns:
        Dict with keys "train_arrays" and "valid_arrays" listing written .npy paths

    """
    root = _project_root()
    train_txt = root / "training_data" / "owt_train.txt"
    valid_txt = root / "training_data" / "owt_valid.txt"

    if not train_txt.exists() or not valid_txt.exists():
        raise FileNotFoundError("training_data/owt_train.txt or owt_valid.txt not found")

    tok = _load_openwebtext_tokenizer()

    out_root = Path(output_dir)
    train_out = out_root / "train" / (train_txt.stem + ".npy")
    valid_out = out_root / "valid" / (valid_txt.stem + ".npy")

    train_written = _encode_file_to_npy(train_txt, tok, sequence_length, train_out, limit_bytes)
    valid_written = _encode_file_to_npy(valid_txt, tok, sequence_length, valid_out, limit_bytes)

    return {
        "train_arrays": [p for p in [train_written] if p],
        "valid_arrays": [p for p in [valid_written] if p],
    }


if __name__ == "__main__":
    encode_openwebtext_to_npy(output_dir="owt_cache", sequence_length=512)
