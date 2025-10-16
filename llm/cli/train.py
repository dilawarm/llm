from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from llm.train.loop import Trainer, TrainingConfig


def _default_arrays(root: Path) -> tuple[list[str], list[str]]:
    cache = root / "owt_cache"
    train = cache / "owt_train.npy"
    valid = cache / "owt_valid.npy"
    trains = [str(train)] if train.exists() else []
    valids = [str(valid)] if valid.exists() else []
    return trains, valids


def make_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Hybrid U-Net Transformer on pretokenized OpenWebText")
    parser.add_argument("--train-arrays", nargs="*", help="Paths to .npy arrays for training", default=None)
    parser.add_argument("--valid-arrays", nargs="*", help="Paths to .npy arrays for validation", default=None)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=1024)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--tokens-per-batch", type=int, default=128 * 512)
    parser.add_argument("--scale-tokens-after", type=int, default=10000)
    parser.add_argument("--scale-tokens-factor", type=float, default=160.0 / 128.0)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--per-param-clip", type=float, default=0.0)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--use-fp8-attention", action="store_true")
    parser.add_argument("--prefer-muon-single", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--min-lr-scale", type=float, default=0.1)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--project", type=str, default="owt-train")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--log-hist-every", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-batches", type=int, default=2)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--non-blocking", action="store_true")
    parser.add_argument("--auto-scale-batch", action="store_true")
    parser.add_argument("--auto-scale-interval", type=int, default=50)
    parser.add_argument("--target-mem-fraction", type=float, default=0.90)
    parser.add_argument("--scale-up-factor", type=float, default=1.2)
    parser.add_argument("--preset", type=str, default=None, help="Hardware preset, e.g., 'h100-80gb'")
    parser.add_argument(
        "--max-duration-minutes",
        type=float,
        default=None,
        help="Optional wall-clock budget in minutes. Training stops after this time and reports final validation.",
    )

    return parser


def _apply_preset_overrides(args: argparse.Namespace) -> argparse.Namespace:
    preset = (args.preset or "").strip().lower()
    if preset == "h100-80gb":
        args.d_model = 768
        args.n_layers = 12
        args.seq_len = 512
        args.tokens_per_batch = 24576
        args.grad_accum = 3
        args.use_amp = True
        args.gradient_checkpointing = True
        args.num_workers = 12
        args.prefetch_batches = 2
        args.pin_memory = True
        args.persistent_workers = True
        args.non_blocking = True
        args.auto_scale_batch = True
        args.auto_scale_interval = 100
        args.target_mem_fraction = 0.95
        args.scale_up_factor = 1.15
        args.use_fp8_attention = True
    return args


def build_config_from_parsed_args(args: argparse.Namespace) -> TrainingConfig:
    args = _apply_preset_overrides(args)

    project_root = Path(__file__).resolve().parents[2]
    default_tr, default_va = _default_arrays(project_root)
    train_arrays = args.train_arrays if args.train_arrays is not None and len(args.train_arrays) > 0 else default_tr
    valid_arrays = args.valid_arrays if args.valid_arrays is not None and len(args.valid_arrays) > 0 else default_va

    cfg = TrainingConfig(
        vocab_size=args.vocab_size,
        sequence_length=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_steps=args.max_steps,
        validate_every=args.validate_every,
        tokens_per_batch=args.tokens_per_batch,
        scale_tokens_after=args.scale_tokens_after,
        scale_tokens_factor=args.scale_tokens_factor,
        use_amp=bool(args.use_amp),
        stochastic_depth_drop=0.1,
        stochastic_depth_drop_final=0.0,
        aux_loss_weight=args.aux_weight,
        label_smoothing=args.label_smoothing,
        grad_clip_norm=args.grad_clip,
        per_param_clip_norm=(args.per_param_clip if args.per_param_clip > 0.0 else None),
        lr=3e-4,
        warmup_steps=args.warmup_steps,
        min_lr_scale=args.min_lr_scale,
        use_advanced_optimizer=True,
        gradient_accumulation_steps=args.grad_accum,
        compile_model=not args.no_compile,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume,
        project=args.project,
        run_name=args.run_name,
        train_arrays=train_arrays,
        valid_arrays=valid_arrays,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        checkpoint_every=args.checkpoint_every,
        log_hist_every=args.log_hist_every,
        use_fp8_attention=bool(args.use_fp8_attention),
        prefer_muon_even_if_single_process=bool(args.prefer_muon_single),
        dataloader_num_workers=int(args.num_workers),
        prefetch_batches=int(args.prefetch_batches),
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        non_blocking_transfer=bool(args.non_blocking),
        auto_scale_batch=bool(args.auto_scale_batch),
        auto_scale_interval=int(args.auto_scale_interval),
        target_mem_fraction=float(args.target_mem_fraction),
        scale_up_factor=float(args.scale_up_factor),
        max_duration_seconds=(float(args.max_duration_minutes) * 60.0 if args.max_duration_minutes is not None else None),
    )
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_argparser()
    args = parser.parse_args(argv)

    os.environ.setdefault("WANDB_DISABLED", "false")

    cfg = build_config_from_parsed_args(args)
    if not cfg.train_arrays or not cfg.valid_arrays:
        print("Missing --train-arrays/--valid-arrays and defaults not found under owt_cache/. Run llm.cli.pretokenize first.")
        return 2

    trainer = Trainer(cfg)
    state = trainer.train()
    print(f"Training finished at step={state['global_step']} best_val_loss={state['best_val_loss']:.4f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
