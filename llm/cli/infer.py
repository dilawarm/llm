"""Simple vLLM inference CLI."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from vllm import LLM, SamplingParams


def make_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run inference using a vLLM checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to the checkpoint directory or file")
    parser.add_argument("--prompt", required=True, help="Prompt to feed into the model")
    parser.add_argument("--max-tokens", type=int, default=128, help="Maximum number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p value")
    parser.add_argument("--top-k", type=int, default=-1, help="Top-k sampling value; -1 disables")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for deterministic generation")
    parser.add_argument("--stop", nargs="*", default=None, help="Optional stop strings")
    parser.add_argument("--num-outputs", type=int, default=1, help="Number of completions to generate")
    return parser


def _build_sampling_params(args: argparse.Namespace) -> SamplingParams:
    kwargs: dict[str, object] = {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "n": args.num_outputs,
    }
    if args.stop:
        kwargs["stop"] = args.stop
    if args.seed is not None:
        kwargs["seed"] = args.seed
    return SamplingParams(**kwargs)


def run_inference(args: argparse.Namespace) -> list[str]:
    checkpoint_path = Path(args.checkpoint).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' does not exist")

    llm = LLM(model=str(checkpoint_path))
    sampling_params = _build_sampling_params(args)
    outputs = llm.generate([args.prompt], sampling_params)

    completions: list[str] = []
    for output in outputs:
        for candidate in output.outputs:
            completions.append(candidate.text)
    return completions


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_argparser()
    args = parser.parse_args(argv)

    try:
        completions = run_inference(args)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected runtime error
        print(f"Failed to run inference: {exc}", file=sys.stderr)
        return 1

    for idx, text in enumerate(completions, start=1):
        print(f"Prompt: {args.prompt}")
        label = "Generated text" if len(completions) == 1 else f"Generated text #{idx}"
        print(f"{label}: {text}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
