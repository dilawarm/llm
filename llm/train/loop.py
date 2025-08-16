from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from llm.model.transformer import HybridUNetTransformer
from llm.train.compile_utils import maybe_compile
from llm.train.logging import WandbLogger
from llm.train.losses import cross_entropy_with_label_smoothing


def compute_batch_size(tokens_per_batch: int, sequence_length: int) -> int:
    return max(1, int(tokens_per_batch // max(1, sequence_length)))


class NpyMemmapDataset(Dataset[torch.Tensor]):
    def __init__(self, npy_paths: list[str]) -> None:
        self.npy_paths = npy_paths
        self._arrays: list[np.memmap] = []
        self._lengths: list[int] = []
        total = 0
        for p in npy_paths:
            arr = np.load(p, mmap_mode="r")
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D array in {p}, got shape {arr.shape}")
            self._arrays.append(arr)
            total += int(arr.shape[0])
            self._lengths.append(total)
        self._total = total

    def __len__(self) -> int:
        """Total number of rows across all arrays."""
        return self._total

    def __getitem__(self, idx: int) -> torch.Tensor:
        # Find which array contains idx
        lo = 0
        for i, end in enumerate(self._lengths):
            if idx < end:
                row = idx - lo
                arr = self._arrays[i]
                x_np = arr[row]
                # Ensure torch.long tensor without copy when possible
                return torch.as_tensor(x_np, dtype=torch.long)
            lo = end
        raise IndexError(idx)


@dataclass
class TrainingConfig:
    vocab_size: int
    sequence_length: int
    d_model: int
    n_heads: int
    n_layers: int

    max_steps: int
    validate_every: int = 500
    tokens_per_batch: int = 4096
    use_amp: bool = True
    stochastic_depth_drop: float = 0.1
    aux_loss_weight: float = 0.1
    label_smoothing: float = 0.1
    grad_clip_norm: float = 1.0
    lr: float = 3e-4
    compile_model: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint_dir: str = "checkpoints"
    resume_from: str | None = None
    project: str = "phase3"
    run_name: str | None = None

    train_arrays: list[str] = None  # type: ignore[assignment]
    valid_arrays: list[str] = None  # type: ignore[assignment]


class Trainer:
    def __init__(self, cfg: TrainingConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model = HybridUNetTransformer(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            seq_len=cfg.sequence_length,
        ).to(self.device)
        if cfg.compile_model:
            self.model = maybe_compile(self.model, enabled=True)

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), eps=1e-9, weight_decay=0.01)

        self.amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and cfg.use_amp) else None

        self.logger = WandbLogger(project=cfg.project, run_name=cfg.run_name)
        self.global_step = 0
        self.best_val = float("inf")

        self.checkpoint_dir = Path(cfg.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if cfg.resume_from is not None:
            self._load_checkpoint(cfg.resume_from)

        self.train_loader = self._build_loader(cfg.train_arrays)
        self.valid_loader = self._build_loader(cfg.valid_arrays, shuffle=False)
        self._train_iter: Iterator[torch.Tensor] | None = None

    def _build_loader(self, npy_paths: list[str], shuffle: bool = True) -> DataLoader[torch.Tensor]:
        ds = NpyMemmapDataset(npy_paths)
        batch_size = compute_batch_size(self.cfg.tokens_per_batch, self.cfg.sequence_length)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=True)

    def _save_checkpoint(self) -> str:
        path = self.checkpoint_dir / f"step_{self.global_step:08d}.pt"
        torch.save(
            {
                "model": self.model.state_dict(),
                "opt": self.opt.state_dict(),
                "step": self.global_step,
                "best_val": self.best_val,
                "cfg": self.cfg.__dict__,
            },
            path,
        )
        return str(path)

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["opt"])
        self.global_step = int(ckpt.get("step", 0))
        self.best_val = float(ckpt.get("best_val", float("inf")))

    def _maybe_stochastic_depth_mask(self) -> list[bool]:
        drop_p = float(self.cfg.stochastic_depth_drop)
        if drop_p <= 0:
            return [False] * len(self.model.blocks)
        # Bernoulli per block
        mask = torch.rand(len(self.model.blocks)) < drop_p
        return [bool(x) for x in mask]

    def _auxiliary_loss(self, logits_at_layer8: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute auxiliary CE loss at layer 8 via shared lm head logits provided
        return cross_entropy_with_label_smoothing(logits_at_layer8, targets, smoothing=self.cfg.label_smoothing)

    def _forward_with_optional_stochastic_depth(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        # We need logits and auxiliary logits at layer 8; implement via manual pass through blocks
        h = self.model.tok_emb(x)
        attn_mask = None
        skipped = self._maybe_stochastic_depth_mask()
        num_dropped = 0
        saves: list[torch.Tensor] = []
        # Down path
        for i in range(8):
            if not skipped[i]:
                h = self.model.blocks[i](h, attn_mask)
            else:
                num_dropped += 1
            saves.append(h)
        # Auxiliary logits at layer 8
        h8 = h
        aux_logits = self.model.lm_head(self.model.ln_f(h8))
        # Up path
        for i in range(8, len(self.model.blocks)):
            if not skipped[i]:
                h = self.model.blocks[i](h, attn_mask)
            else:
                num_dropped += 1
            mixer = self.model.mixers[i - 8]
            h = mixer(saves[len(self.model.blocks) - 1 - i], h)
        h = self.model.ln_f(h)
        logits = self.model.lm_head(h)
        return logits, aux_logits, num_dropped

    def _iter_batches(self, loader: DataLoader[torch.Tensor]) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for batch in loader:
            x = batch.to(self.device, non_blocking=False)
            y = x.clone()
            yield x, y

    def _next_train_batch(self) -> torch.Tensor:
        if self._train_iter is None:
            self._train_iter = iter(self.train_loader)
        try:
            batch = next(self._train_iter)
        except StopIteration:
            self._train_iter = iter(self.train_loader)
            batch = next(self._train_iter)
        return batch

    def _validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        num_tokens = 0
        with torch.no_grad():
            for x, y in self._iter_batches(self.valid_loader):
                if self.amp_dtype is not None:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                        logits, _aux, _ = self._forward_with_optional_stochastic_depth(x)
                        loss = cross_entropy_with_label_smoothing(logits, y, smoothing=self.cfg.label_smoothing)
                else:
                    logits, _aux, _ = self._forward_with_optional_stochastic_depth(x)
                    loss = cross_entropy_with_label_smoothing(logits, y, smoothing=self.cfg.label_smoothing)
                total_loss += float(loss.item()) * x.numel()
                num_tokens += int(x.numel())
        val_loss = total_loss / max(1, num_tokens)
        return val_loss

    def _log(self, data: dict[str, Any]) -> None:
        self.logger.log(data, step=self.global_step)

    def _train_one_step(self) -> dict[str, float]:
        self.model.train()
        x = self._next_train_batch().to(self.device)
        y = x.clone()

        t0 = time.time()
        self.opt.zero_grad(set_to_none=True)
        if self.amp_dtype is not None:
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                logits, aux_logits, num_dropped = self._forward_with_optional_stochastic_depth(x)
                loss_main = cross_entropy_with_label_smoothing(logits, y, smoothing=self.cfg.label_smoothing)
                loss_aux = self._auxiliary_loss(aux_logits, y)
                loss = loss_main + self.cfg.aux_loss_weight * loss_aux
        else:
            logits, aux_logits, num_dropped = self._forward_with_optional_stochastic_depth(x)
            loss_main = cross_entropy_with_label_smoothing(logits, y, smoothing=self.cfg.label_smoothing)
            loss_aux = self._auxiliary_loss(aux_logits, y)
            loss = loss_main + self.cfg.aux_loss_weight * loss_aux
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
        self.opt.step()
        dt = time.time() - t0

        tokens = int(x.numel())
        tps = tokens / max(dt, 1e-9)
        scalars = {
            "loss_total": float(loss.item()),
            "loss_main": float(loss_main.item()),
            "loss_aux": float(loss_aux.item()),
            "num_dropped_blocks": float(num_dropped),
            "batch_tokens_per_sec": float(tps),
        }
        return scalars

    def train(self) -> dict[str, Any]:
        while self.global_step < self.cfg.max_steps:
            scalars = self._train_one_step()
            self.global_step += 1
            # Logging
            self._log(
                {
                    "train/loss": scalars["loss_total"],
                    "batch/size": compute_batch_size(self.cfg.tokens_per_batch, self.cfg.sequence_length),
                    "batch/tokens_per_sec": scalars["batch_tokens_per_sec"],
                    "regularization/dropped_blocks": scalars["num_dropped_blocks"],
                }
            )

            if self.global_step % self.cfg.validate_every == 0 or self.global_step == self.cfg.max_steps:
                val = self._validate()
                self.best_val = min(self.best_val, val)
                self._log({"val/loss": val, "val/best": self.best_val})
                self._save_checkpoint()

        self.logger.finish()
        return {"global_step": self.global_step, "best_val_loss": self.best_val}
