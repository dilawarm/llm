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
from llm.train.optim import (
    CosineWithWarmup,
    PerLayerClipper,
    build_advanced_optimizer,
)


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
                # Ensure writable array to avoid PyTorch warning/UB with non-writable memmap slices
                if not x_np.flags.writeable:
                    x_np = np.array(x_np, copy=True)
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
    scale_tokens_after: int | None = None
    scale_tokens_factor: float = 1.0
    use_amp: bool = True
    stochastic_depth_drop: float = 0.1
    stochastic_depth_drop_final: float | None = None
    aux_loss_weight: float = 0.1
    label_smoothing: float = 0.1
    grad_clip_norm: float = 1.0
    per_param_clip_norm: float | None = None
    lr: float = 3e-4
    warmup_steps: int = 1000
    min_lr_scale: float = 0.1
    use_advanced_optimizer: bool = True
    gradient_accumulation_steps: int = 1
    compile_model: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp8_attention: bool = False
    prefer_muon_even_if_single_process: bool = False

    checkpoint_dir: str = "checkpoints"
    resume_from: str | None = None
    project: str = "phase3"
    run_name: str | None = None

    train_arrays: list[str] = None  # type: ignore[assignment]
    valid_arrays: list[str] = None  # type: ignore[assignment]
    gradient_checkpointing: bool = False
    checkpoint_every: int = 1
    log_hist_every: int = 1000

    # Performance and input pipeline tuning
    dataloader_num_workers: int = 0
    prefetch_batches: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    non_blocking_transfer: bool = True

    # Automatic batch scaling to better use memory
    auto_scale_batch: bool = False
    auto_scale_interval: int = 50
    target_mem_fraction: float = 0.90
    scale_up_factor: float = 1.2


class Trainer:
    def __init__(self, cfg: TrainingConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        # Enable TF32 for additional throughput on Ampere+/Hopper
        if self.device.type == "cuda":
            try:
                torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
                torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]
                torch.backends.cudnn.benchmark = True  # type: ignore[attr-defined]
            except Exception:
                pass
        self.model = HybridUNetTransformer(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            seq_len=cfg.sequence_length,
            gradient_checkpointing=cfg.gradient_checkpointing,
            checkpoint_every=cfg.checkpoint_every,
            use_fp8_attention=cfg.use_fp8_attention,
        ).to(self.device)
        if cfg.compile_model:
            self.model = maybe_compile(self.model, enabled=True)

        if cfg.use_advanced_optimizer:
            self.opt, self._opt_meta = build_advanced_optimizer(
                self.model,
                use_muon_preferred=True,
                allow_without_dist=cfg.prefer_muon_even_if_single_process,
            )
        else:
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), eps=1e-9, weight_decay=0.01)
            self._opt_meta = {}

        self.scheduler = CosineWithWarmup(optimizer=self.opt, warmup_steps=cfg.warmup_steps, total_steps=cfg.max_steps, min_lr_scale=cfg.min_lr_scale)

        self.amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and cfg.use_amp) else None

        self.logger = WandbLogger(project=cfg.project, run_name=cfg.run_name)
        self.global_step = 0
        self.best_val = float("inf")
        self.optimizer_step_count = 0
        # Exponential moving average for smoothed training loss
        self._loss_ema: float | None = None

        self.checkpoint_dir = Path(cfg.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if cfg.resume_from is not None:
            self._load_checkpoint(cfg.resume_from)

        self.current_tokens_per_batch = float(cfg.tokens_per_batch)
        self.train_loader = self._build_loader(cfg.train_arrays)
        self.valid_loader = self._build_loader(cfg.valid_arrays, shuffle=False)
        self._train_iter: Iterator[torch.Tensor] | None = None

        self._clipper = PerLayerClipper(max_norm=cfg.per_param_clip_norm or cfg.grad_clip_norm)

        # Feature usage logging snapshot (one-time)
        try:
            self._log(
                {
                    "features/compile_model": bool(cfg.compile_model),
                    "features/use_amp": bool(cfg.use_amp),
                    "features/use_fp8_attention": bool(cfg.use_fp8_attention),
                    "features/advanced_optimizer": bool(cfg.use_advanced_optimizer),
                }
            )
        except Exception:
            pass

    def _build_loader(self, npy_paths: list[str], shuffle: bool = True) -> DataLoader[torch.Tensor]:
        ds = NpyMemmapDataset(npy_paths)
        batch_size = compute_batch_size(int(self.current_tokens_per_batch), self.cfg.sequence_length)
        num_workers = int(self.cfg.dataloader_num_workers)
        # prefetch_factor only valid when num_workers > 0
        dl_kwargs: dict[str, Any] = {
            "dataset": ds,
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
            "drop_last": True,
            "pin_memory": bool(self.cfg.pin_memory) if self.device.type == "cuda" else False,
        }
        if num_workers > 0:
            dl_kwargs["prefetch_factor"] = int(max(2, self.cfg.prefetch_batches))
            dl_kwargs["persistent_workers"] = bool(self.cfg.persistent_workers)
        loader: DataLoader[torch.Tensor] = DataLoader(**dl_kwargs)  # type: ignore[arg-type]
        # Attach attribute for tests to introspect
        if num_workers > 0:
            setattr(loader, "_prefetch_factor", int(max(2, self.cfg.prefetch_batches)))
        else:
            setattr(loader, "_prefetch_factor", 0)
        return loader

    def _rebuild_train_loader_if_needed(self) -> None:
        if self.cfg.scale_tokens_after is None:
            return
        if self.global_step == self.cfg.scale_tokens_after:
            self.current_tokens_per_batch = float(self.current_tokens_per_batch) * float(self.cfg.scale_tokens_factor)
            self.train_loader = self._build_loader(self.cfg.train_arrays)
            self._train_iter = None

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
        # Linearly schedule drop probability from initial to final if provided
        if self.cfg.stochastic_depth_drop_final is not None and self.cfg.max_steps > 0:
            t = min(self.global_step, self.cfg.max_steps)
            p0 = float(self.cfg.stochastic_depth_drop)
            p1 = float(self.cfg.stochastic_depth_drop_final)
            drop_p = p0 + (p1 - p0) * (t / float(self.cfg.max_steps))
        else:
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
        num_layers = len(self.model.blocks)
        skipped = self._maybe_stochastic_depth_mask()
        num_dropped = 0
        saves: list[torch.Tensor] = []
        # Number of layers in the "down" path is capped by available layers
        down_layers = min(8, num_layers)
        # Down path
        for i in range(down_layers):
            if not skipped[i]:
                h = self.model.blocks[i](h, attn_mask)
            else:
                num_dropped += 1
            saves.append(h)
        # Auxiliary logits at the end of the down path
        h_down = h
        aux_logits = self.model.lm_head(self.model.ln_f(h_down))
        # Up path (only if there are layers beyond the down path)
        for i in range(down_layers, num_layers):
            if not skipped[i]:
                h = self.model.blocks[i](h, attn_mask)
            else:
                num_dropped += 1
            # Map to reverse skip connection index safely
            if len(saves) > 0:
                skip_idx = max(0, len(saves) - 1 - (i - down_layers))
                mixer = self.model.mixers[i - down_layers]
                h = mixer(saves[skip_idx], h)
        h = self.model.ln_f(h)
        logits = self.model.lm_head(h)
        return logits, aux_logits, num_dropped

    def _iter_batches(self, loader: DataLoader[torch.Tensor]) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for batch in loader:
            x = batch.to(self.device, non_blocking=bool(self.cfg.non_blocking_transfer))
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
        t0 = time.time()
        total_tokens = 0
        micro_steps = max(1, int(self.cfg.gradient_accumulation_steps))
        self.opt.zero_grad(set_to_none=True)
        loss_total = torch.tensor(0.0, device=self.device)
        loss_main_last = torch.tensor(0.0, device=self.device)
        loss_aux_last = torch.tensor(0.0, device=self.device)
        num_dropped_last = 0
        for m in range(micro_steps):
            x = self._next_train_batch().to(self.device, non_blocking=bool(self.cfg.non_blocking_transfer))
            y = x.clone()
            total_tokens += int(x.numel())
            if self.amp_dtype is not None:
                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    logits, aux_logits, num_dropped = self._forward_with_optional_stochastic_depth(x)
                    loss_main = cross_entropy_with_label_smoothing(logits, y, smoothing=self.cfg.label_smoothing)
                    loss_aux = self._auxiliary_loss(aux_logits, y)
                    loss = (loss_main + self.cfg.aux_loss_weight * loss_aux) / float(micro_steps)
            else:
                logits, aux_logits, num_dropped = self._forward_with_optional_stochastic_depth(x)
                loss_main = cross_entropy_with_label_smoothing(logits, y, smoothing=self.cfg.label_smoothing)
                loss_aux = self._auxiliary_loss(aux_logits, y)
                loss = (loss_main + self.cfg.aux_loss_weight * loss_aux) / float(micro_steps)
            loss.backward()  # type: ignore[no-untyped-call]
            loss_total = loss_total + loss.detach()
            loss_main_last = loss_main.detach()
            loss_aux_last = loss_aux.detach()
            num_dropped_last = num_dropped
        # Gradient clipping and stats
        total_gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm))
        per_param_max = None
        if self.cfg.per_param_clip_norm is not None:
            norms = self._clipper.clip(self.model)
            if norms:
                per_param_max = float(max(norms.values()))
        self.opt.step()
        self.optimizer_step_count += 1
        self.scheduler.step()
        dt = time.time() - t0

        tps = total_tokens / max(dt, 1e-9)
        # Memory stats
        allocated_gb = 0.0
        reserved_gb = 0.0
        if torch.cuda.is_available() and self.device.type == "cuda":
            try:
                allocated_gb, reserved_gb, _total_gb = self._memory_stats_gb()
            except Exception:
                allocated_gb = reserved_gb = 0.0

        scalars = {
            "loss_total": float(loss_total.item()),
            "loss_main": float(loss_main_last.item()),
            "loss_aux": float(loss_aux_last.item()),
            "num_dropped_blocks": float(num_dropped_last),
            "batch_tokens_per_sec": float(tps),
            "mem/allocated_gb": float(allocated_gb),
            "mem/reserved_gb": float(reserved_gb),
            "micro_steps": float(micro_steps),
            "grad/global_norm": float(total_gnorm),
        }
        if per_param_max is not None:
            scalars["grad/per_param_max"] = float(per_param_max)
        return scalars

    def train(self) -> dict[str, Any]:
        while self.global_step < self.cfg.max_steps:
            # Possibly scale tokens_per_batch and rebuild loader
            self._rebuild_train_loader_if_needed()
            try:
                scalars = self._train_one_step()
            except torch.OutOfMemoryError:
                # Automatic recovery: reduce tokens_per_batch by 50% (min 1 batch) and rebuild loader, then retry
                reduced = max(1.0, float(self.current_tokens_per_batch) * 0.5)
                if reduced >= float(self.current_tokens_per_batch) and self.train_loader.batch_size == 1:
                    # Cannot reduce further; re-raise
                    raise
                self.current_tokens_per_batch = reduced
                self.train_loader = self._build_loader(self.cfg.train_arrays)
                self._train_iter = None
                scalars = self._train_one_step()
            self.global_step += 1
            # Logging
            self._log(
                {
                    "train/loss": scalars["loss_total"],
                    "train/loss_ema": (self._loss_ema if self._loss_ema is not None else scalars["loss_total"]),
                    "batch/size": compute_batch_size(int(self.current_tokens_per_batch), self.cfg.sequence_length),
                    "batch/tokens_per_sec": scalars["batch_tokens_per_sec"],
                    "regularization/dropped_blocks": scalars["num_dropped_blocks"],
                    "mem/allocated_gb": scalars["mem/allocated_gb"],
                    "mem/reserved_gb": scalars["mem/reserved_gb"],
                }
            )
            # Update EMA after logging the current raw value
            try:
                decay = 0.95
                if self._loss_ema is None:
                    self._loss_ema = float(scalars["loss_total"])
                else:
                    self._loss_ema = float(decay * self._loss_ema + (1.0 - decay) * float(scalars["loss_total"]))
            except Exception:
                pass
            # Log LR per param group
            for idx, group in enumerate(self.opt.param_groups):
                lr = float(group.get("lr", 0.0))
                self._log({f"lr/group_{idx}": lr})
            # Log gradient stats if available
            grad_dict: dict[str, float] = {"grad/global_norm": float(scalars.get("grad/global_norm", 0.0))}
            if "grad/per_param_max" in scalars:
                grad_dict["grad/per_param_max"] = float(scalars["grad/per_param_max"])
            self._log(grad_dict)

            # Optionally scale up batch tokens to target memory utilization
            if self.cfg.auto_scale_batch and (self.global_step % max(1, int(self.cfg.auto_scale_interval)) == 0):
                try:
                    alloc_gb, reserv_gb, total_gb = self._memory_stats_gb()
                    frac = (reserv_gb / max(total_gb, 1e-6)) if total_gb > 0 else 0.0
                    if frac < float(self.cfg.target_mem_fraction):
                        new_tokens = float(self.current_tokens_per_batch) * float(self.cfg.scale_up_factor)
                        # Guard against exploding batch; rely on OOM handler to shrink if too big
                        self.current_tokens_per_batch = new_tokens
                        self.train_loader = self._build_loader(self.cfg.train_arrays)
                        self._train_iter = None
                        self._log(
                            {
                                "auto_scale/tokens_per_batch": float(self.current_tokens_per_batch),
                                "auto_scale/mem_fraction": float(frac),
                            }
                        )
                except Exception:
                    pass
            # Periodic histograms for gates and embeddings
            if self.cfg.log_hist_every > 0 and (self.global_step % self.cfg.log_hist_every == 0):
                try:
                    for name, p in self.model.named_parameters():
                        if name.endswith(".gate") or name.endswith("tok_emb.weight"):
                            self.logger.log_histogram(name=f"hist/{name}", values=p.detach().float().cpu().flatten().numpy(), step=self.global_step)
                except Exception:
                    pass

            if self.global_step % self.cfg.validate_every == 0 or self.global_step == self.cfg.max_steps:
                val = self._validate()
                self.best_val = min(self.best_val, val)
                self._log({"val/loss": val, "val/best": self.best_val})
                self._save_checkpoint()

        self.logger.finish()
        return {"global_step": self.global_step, "best_val_loss": self.best_val}

    # ---- Helpers ----
    def _memory_stats_gb(self) -> tuple[float, float, float]:
        """Return (allocated_gb, reserved_gb, total_gb) for CUDA device 0."""
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return (0.0, 0.0, 0.0)
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        props = torch.cuda.get_device_properties(0)
        total = float(getattr(props, "total_memory", 0) / (1024**3))
        return (float(allocated), float(reserved), float(total))
