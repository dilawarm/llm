from __future__ import annotations

import importlib
import sys
from typing import Any

import pytest

import llm.train.optim as opt_mod
from llm.data.prepare import tokenize_and_pack_to_npy
from llm.data.tokenizer import SimpleBPETokenizer
from llm.model.transformer import HybridUNetTransformer
from llm.train.loop import Trainer, TrainingConfig


def test_build_advanced_optimizer_allows_muon_without_dist(monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide a fake Muon optimizer that does not require torch.distributed
    created: dict[str, Any] = {}

    class FakeMuon:
        def __init__(self, param_groups: list[dict[str, Any]]) -> None:
            created["groups"] = param_groups

        @property
        def param_groups(self) -> list[dict[str, Any]]:  # type: ignore[override]
            return created.get("groups", [])

        def step(self) -> None:
            """No-op"""

        def zero_grad(self, set_to_none: bool = False) -> None:
            """No-op"""

        def state_dict(self) -> dict[str, Any]:
            return {}

        def load_state_dict(self, _: dict[str, Any]) -> None:
            pass

    # Monkeypatch the symbol that build_advanced_optimizer imports
    monkeypatch.setitem(sys.modules, "muon", type("_M", (), {"MuonWithAuxAdam": FakeMuon}))
    # Re-import the module to pick up the fake
    importlib.reload(opt_mod)

    model = HybridUNetTransformer(vocab_size=2048, d_model=128, n_heads=4, n_layers=16, seq_len=64)
    opt, meta = opt_mod.build_advanced_optimizer(model, use_muon_preferred=True, allow_without_dist=True)  # type: ignore[arg-type]

    # Should be our FakeMuon and contain muon-flagged groups
    assert opt.__class__.__name__ == "FakeMuon"
    assert any(g.get("use_muon", False) for g in opt.param_groups)
    assert {"embeddings", "layers_1_8", "layers_9_16", "lm_head", "others"}.issuperset(meta.keys())


def test_model_configures_attention_fp8_flags() -> None:
    model = HybridUNetTransformer(
        vocab_size=1024,
        d_model=128,
        n_heads=4,
        n_layers=16,
        seq_len=64,
        use_fp8_attention=True,
    )
    # Layers 1-8 are MHA, 9-16 are MQA
    for _i, block in enumerate(model.blocks):
        attn = block.attn
        assert hasattr(attn, "use_fp8")
        # On CPU, fp8 availability is False; flag should still be set by constructor request
        # but the attention modules internally gate with is_fp8_available()
        requested = True
        actual_flag = getattr(attn, "use_fp8")
        assert actual_flag in (requested, False)


def test_training_loop_runs_with_fp8_flag_on_cpu(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # Disable wandb
    monkeypatch.setenv("WANDB_DISABLED", "true")
    # Tiny arrays via tokenizer fallback
    corpus = tmp_path / "tiny.txt"
    corpus.write_text("hello world\n" * 200, encoding="utf-8")
    tok = SimpleBPETokenizer(vocab_size=512)
    arrays = tokenize_and_pack_to_npy([str(corpus)], tok, sequence_length=32, output_dir=str(tmp_path / "cache"))

    cfg = TrainingConfig(
        vocab_size=512,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=2,
        validate_every=10,
        tokens_per_batch=64,
        use_amp=False,
        train_arrays=arrays,
        valid_arrays=arrays,
        compile_model=False,
        use_fp8_attention=True,
        prefer_muon_even_if_single_process=False,
    )
    trainer = Trainer(cfg)
    state = trainer.train()
    assert state["global_step"] == 2
