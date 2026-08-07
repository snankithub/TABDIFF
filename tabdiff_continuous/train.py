"""Training: Phase 0 embedding warm-start and Phase 1 joint diffusion training."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn, optim

from tabdiff_continuous.data.registry import ColumnRegistry, ColumnType
from tabdiff_continuous.diffusion.kernels import forward_process
from tabdiff_continuous.diffusion.schedules import ColumnSchedule
from tabdiff_continuous.losses import total_loss
from tabdiff_continuous.model.denoiser import Denoiser


def _min_pairwise_distance(E: torch.Tensor) -> float:
    with torch.no_grad():
        dist = torch.cdist(E.detach(), E.detach())
        eye = torch.eye(dist.size(0), device=E.device, dtype=torch.bool)
        dist = dist.masked_fill(eye, float("inf"))
        return float(dist.min())


def phase_0_embedding_warm_start(
    model: Denoiser,
    registry: ColumnRegistry,
    category_indices: dict[str, torch.Tensor],
    warm_start_steps: int = 2000,
    min_separation: float | None = None,
    lr: float = 1e-3,
    batch_size: int = 256,
) -> None:
    """Warm-start nominal embeddings via throwaway classifier."""
    nominal_cols = [c for c, s in registry.items() if s.type == ColumnType.NOMINAL]
    if not nominal_cols:
        return

    if min_separation is None:
        # Sensible default: half of mean pairwise distance for well-separated init.
        min_separation = 0.5

    optimizer = optim.Adam([model.nominal_tables[c].E_live for c in nominal_cols], lr=lr)

    for col in nominal_cols:
        spec = registry[col]
        indices = category_indices[col]
        classifier = nn.Linear(spec.embedding_dim, spec.cardinality).to(indices.device)
        opt = optim.Adam(list(classifier.parameters()) + [model.nominal_tables[col].E_live], lr=lr)
        n = indices.size(0)
        for step in range(warm_start_steps):
            idx = torch.randint(0, n, (batch_size,), device=indices.device)
            targets = indices[idx]
            embed = model.nominal_tables[col].E_live[targets]
            logits = classifier(embed)
            loss = nn.functional.cross_entropy(logits, targets)
            opt.zero_grad()
            loss.backward()
            opt.step()

        dist = _min_pairwise_distance(model.nominal_tables[col].E_live)
        if dist <= min_separation:
            raise RuntimeError(
                f"Phase 0 min_separation gate failed for {col}: {dist:.4f} <= {min_separation:.4f}. "
                "Increase warm_start_steps or improve initialization."
            )
        # Initialize E_target from the trained live table.
        with torch.no_grad():
            model.nominal_tables[col].E_target.copy_(model.nominal_tables[col].E_live)


def build_schedules(
    registry: ColumnRegistry,
    sigma_min: float,
    sigma_max: float,
    pi_logit_init: float,
    nu_mode: str,
    nu_grid: list[float] | None,
) -> dict[str, ColumnSchedule]:
    return {
        col: ColumnSchedule(
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            heavy_tailed=spec.heavy_tailed,
            pi_logit_init=pi_logit_init,
            nu_mode=nu_mode,
            nu_grid=nu_grid,
        )
        for col, spec in registry.items()
    }


def make_optimizer(model: Denoiser, schedules: dict[str, ColumnSchedule], lr: float) -> optim.Optimizer:
    params = list(model.parameters())
    for s in schedules.values():
        params.extend(s.parameters())
    return optim.Adam(params, lr=lr)


def _shape_trend_fidelity(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    registry: ColumnRegistry,
) -> float:
    """Simple shape+trend proxy: negative mean marginal KS statistic."""
    from scipy.stats import ks_2samp

    scores = []
    for col in real.columns:
        if registry[col].type in (ColumnType.NUMERICAL, ColumnType.ORDINAL):
            scores.append(ks_2samp(real[col].dropna(), synthetic[col].dropna()).statistic)
    if not scores:
        return 0.0
    return -float(np.mean(scores))


class CheckpointManager:
    def __init__(self, metric_fn: Callable[[pd.DataFrame, pd.DataFrame], float], ckpt_dir: Path):
        self.metric_fn = metric_fn
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_metric = -float("inf")
        self.best_path: Path | None = None

    def maybe_save(
        self,
        step: int,
        model: nn.Module,
        schedules: dict[str, ColumnSchedule],
        registry: ColumnRegistry,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
    ) -> float:
        metric = self.metric_fn(real, synthetic)
        if metric > self.best_metric:
            self.best_metric = metric
            path = self.ckpt_dir / f"best_{step}.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "schedules": {c: s.state_dict() for c, s in schedules.items()},
                    "registry": registry,
                    "step": step,
                    "metric": metric,
                },
                path,
            )
            self.best_path = path
        return metric


def phase_1_joint_training(
    model: Denoiser,
    schedules: dict[str, ColumnSchedule],
    registry: ColumnRegistry,
    dataset: dict[str, torch.Tensor],
    category_indices: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    config: dict,
    val_real: pd.DataFrame | None = None,
    val_synthetic_fn: Callable[[], pd.DataFrame] | None = None,
) -> dict:
    """Joint diffusion training loop."""
    device = next(model.parameters()).device
    optimizer = make_optimizer(model, schedules, config.get("lr", 1e-3))

    steps = config.get("train_steps", 10000)
    batch_size = config.get("batch_size", 256)
    val_interval = config.get("val_interval", 500)
    lambda_repel = config.get("lambda_repel", 0.05)
    default_margin = 0.5
    margin = config.get("margin", default_margin)
    n = next(iter(dataset.values())).size(0)

    ckpt_manager: CheckpointManager | None = None
    if val_real is not None and val_synthetic_fn is not None:
        ckpt_dir = Path(config.get("checkpoint_dir", "./checkpoints"))
        ckpt_manager = CheckpointManager(lambda r, s: _shape_trend_fidelity(r, s, registry), ckpt_dir)

    losses = []
    for step in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=device)
        x0 = {col: dataset[col][idx].to(device) for col in dataset}
        mask = {col: masks[col][idx].to(device) for col in masks}
        t = torch.rand(batch_size, device=device)

        nominal_embeddings = {
            col: model.nominal_tables[col].E_live
            for col, spec in registry.items()
            if spec.type == ColumnType.NOMINAL
        }
        xt = forward_process(x0, mask, t, registry, schedules, nominal_embeddings)
        x0_hat = model(xt, t)

        true_idx = {col: category_indices[col][idx].to(device) for col in category_indices}
        loss = total_loss(
            x0_hat,
            x0,
            mask,
            true_idx,
            registry,
            schedules,
            model,
            lambda_repel=lambda_repel,
            margin=margin,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        for col, spec in registry.items():
            if spec.type == ColumnType.NOMINAL:
                model.nominal_tables[col].update_target()

        losses.append(float(loss.detach()))

        if ckpt_manager is not None and (step + 1) % val_interval == 0:
            syn = val_synthetic_fn()
            metric = ckpt_manager.maybe_save(step + 1, model, schedules, registry, val_real, syn)
            print(f"Step {step + 1}: loss={losses[-1]:.4f} val_metric={metric:.4f}")

    return {"losses": losses, "best_checkpoint": ckpt_manager.best_path if ckpt_manager else None}
