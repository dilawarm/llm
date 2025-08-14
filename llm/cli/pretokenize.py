from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from llm.data.prepare import tokenize_and_pack_to_shards
from llm.data.tokenizer import SimpleBPETokenizer, get_gpt2_tokenizer


def _default_files(root: Path) -> list[str]:
    train = root / "training_data" / "owt_train.txt"
    valid = root / "training_data" / "owt_valid.txt"
    paths: list[str] = []
    if train.exists():
        paths.append(str(train))
    if valid.exists():
        paths.append(str(valid))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pretokenize and shard OpenWebText .txt files")
    parser.add_argument(
        "--files",
        nargs="*",
        help="Input .txt files. Defaults to training_data/owt_train.txt and training_data/owt_valid.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="cache",
        help="Output directory to write shard .pt files (default: cache)",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=512,
        help="Sequence length for packing (default: 512)",
    )
    parser.add_argument(
        "--shard-rows",
        type=int,
        default=65536,
        help="Number of rows per shard file (default: 65536)",
    )
    parser.add_argument(
        "--use-simple-tokenizer",
        action="store_true",
        help="Use SimpleBPETokenizer fallback instead of HF GPT-2 tokenizer",
    )

    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[2]
    files = args.files if args.files else _default_files(project_root)
    if not files:
        print("No input files found. Provide --files or ensure training_data/owt_*.txt exist.")
        return 1

    tokenizer = SimpleBPETokenizer() if args.use_simple_tokenizer else get_gpt2_tokenizer()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pretokenizing {len(files)} files with seq_len={args.sequence_length} -> {out_dir}")
    shard_paths = tokenize_and_pack_to_shards(
        text_files=files,
        tokenizer=tokenizer,
        sequence_length=args.sequence_length,
        output_dir=str(out_dir),
        shard_rows=args.shard_rows,
    )
    print(f"Wrote {len(shard_paths)} shard(s)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
