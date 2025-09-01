from __future__ import annotations

from pathlib import Path

import pytest

from llm.cli import train as cli_train
from llm.train.loop import compute_batch_size


def test_make_argparser_and_preset_80gb_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_DISABLED", "true")

    parser = cli_train.make_argparser()
    args = parser.parse_args(
        [
            "--train-arrays",
            str(tmp_path / "tr.npy"),
            "--valid-arrays",
            str(tmp_path / "va.npy"),
            "--preset",
            "h100-80gb",
            "--max-steps",
            "1",
        ]
    )
    cfg = cli_train.build_config_from_parsed_args(args)

    assert cfg.d_model == 768
    assert cfg.n_layers == 12
    assert cfg.sequence_length == 512

    assert cfg.tokens_per_batch == 24576
    assert cfg.gradient_accumulation_steps == 3

    assert cfg.use_amp is True
    assert cfg.gradient_checkpointing is True
    assert cfg.auto_scale_batch is True
    assert cfg.auto_scale_interval == 100
    assert pytest.approx(cfg.target_mem_fraction) == 0.95
    assert pytest.approx(cfg.scale_up_factor) == 1.15
    assert cfg.use_fp8_attention is True

    assert cfg.dataloader_num_workers == 12
    assert cfg.prefetch_batches == 2
    assert cfg.pin_memory is True
    assert cfg.persistent_workers is True
    assert cfg.non_blocking_transfer is True


def test_preset_80gb_batch_size_computation(monkeypatch: pytest.MonkeyPatch) -> None:
    bs = compute_batch_size(tokens_per_batch=24576, sequence_length=512)
    assert bs == 48
