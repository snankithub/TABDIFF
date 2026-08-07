"""End-to-end sampling entrypoint."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from tabdiff_continuous.data.encoders.nominal import build_index
from tabdiff_continuous.data.registry import ColumnRegistry, ColumnType, registry_from_state
from tabdiff_continuous.diffusion.schedules import ColumnSchedule
from tabdiff_continuous.model.denoiser import Denoiser
from tabdiff_continuous.sampler import sample_step


def build_noise_batch(
    n: int,
    registry: ColumnRegistry,
    schedules: dict[str, ColumnSchedule],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Initialize xt as noise at t=1 for each column."""
    batch: dict[str, torch.Tensor] = {}
    for col, spec in registry.items():
        sigma = schedules[col].sigma(torch.ones(n, device=device))
        if spec.type == ColumnType.NOMINAL:
            dim = spec.embedding_dim
            batch[col] = torch.randn(n, dim, device=device) * sigma.view(-1, 1)
        else:
            batch[col] = torch.randn(n, device=device) * sigma
    return batch


def decode_batch(
    xt: dict[str, torch.Tensor],
    x0_hat: dict[str, torch.Tensor],
    registry: ColumnRegistry,
    numerical_encoders: dict,
    ordinal_cutpoints: dict,
    nominal_indices: dict,
) -> tuple[pd.DataFrame, dict]:
    """Decode continuous latents back to original tabular space."""
    data: dict[str, np.ndarray] = {}
    diagnostics: dict = {}

    for col, spec in registry.items():
        if spec.type == ColumnType.NUMERICAL:
            vals = numerical_encoders[col].inverse_transform(xt[col])
            data[col] = vals.numpy()
        elif spec.type == ColumnType.ORDINAL:
            from tabdiff_continuous.data.encoders.ordinal import decode_ordinal

            idx = decode_ordinal(xt[col], ordinal_cutpoints[col])
            cats = [nominal_indices[col][i] for i in range(spec.cardinality)]
            # nominal_indices for ordinal maps int -> category if stored similarly.
            data[col] = np.array([cats[i.item()] for i in idx])
        elif spec.type == ColumnType.NOMINAL:
            E_target = None  # placeholder; will be filled below
            break

    # Need model to access E_target; decode logic moved to decode_with_model.
    return pd.DataFrame(data), diagnostics


def decode_with_model(
    xt: dict[str, torch.Tensor],
    model: Denoiser,
    registry: ColumnRegistry,
    numerical_encoders: dict | None,
    ordinal_cutpoints: dict | None,
    nominal_index_maps: dict,
) -> tuple[pd.DataFrame, dict]:
    """Full decode using model's E_target for nominal columns."""
    data: dict[str, np.ndarray] = {}
    diagnostics: dict = {}

    for col, spec in registry.items():
        if spec.type == ColumnType.NUMERICAL:
            if numerical_encoders:
                vals = numerical_encoders[col].inverse_transform(xt[col])
                data[col] = vals.numpy()
            else:
                data[col] = xt[col].detach().cpu().numpy()
        elif spec.type == ColumnType.ORDINAL:
            from tabdiff_continuous.data.encoders.ordinal import decode_ordinal

            idx = decode_ordinal(xt[col], ordinal_cutpoints[col])
            cat_map = nominal_index_maps[col]
            inv_map = {v: k for k, v in cat_map.items()}
            data[col] = np.array([inv_map[i.item()] for i in idx])
        elif spec.type == ColumnType.NOMINAL:
            E_target = model.nominal_tables[col].E_target
            dist = torch.cdist(xt[col].unsqueeze(0), E_target.unsqueeze(0)).squeeze(0)
            sorted_dist, _ = torch.sort(dist, dim=-1)
            nearest = sorted_dist[:, 0]
            second = sorted_dist[:, 1]
            confidence = (second - nearest).detach().cpu().numpy()
            category_idx = dist.argmin(dim=-1).detach().cpu().numpy()
            cat_map = nominal_index_maps[col]
            inv_map = {v: k for k, v in cat_map.items()}
            data[col] = np.array([inv_map[int(i)] for i in category_idx])
            diagnostics[col] = {"confidence": confidence}

    return pd.DataFrame(data), diagnostics


def sample_table(
    model: Denoiser,
    registry: ColumnRegistry,
    schedules: dict[str, ColumnSchedule],
    n: int,
    num_steps: int,
    observed: dict[str, torch.Tensor] | None = None,
    observed_mask: dict[str, torch.Tensor] | None = None,
    constraint_fns: list[Callable] | None = None,
    guidance_scale_fn: Callable[[torch.Tensor], float] | None = None,
    numerical_encoders: dict | None = None,
    ordinal_cutpoints: dict | None = None,
    nominal_index_maps: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Sample a synthetic table end to end."""
    device = next(model.parameters()).device
    xt = build_noise_batch(n, registry, schedules, device)

    if observed is None:
        observed: dict[str, torch.Tensor] = {}
        observed_mask: dict[str, torch.Tensor] = {}
        for col, spec in registry.items():
            if spec.type == ColumnType.NOMINAL:
                observed[col] = torch.zeros(n, dtype=torch.long, device=device)
            else:
                observed[col] = torch.zeros_like(xt[col])
            observed_mask[col] = torch.zeros(n, dtype=torch.bool, device=device)

    if guidance_scale_fn is None:
        guidance_scale_fn = lambda t: 0.0

    ts = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
    for i in range(num_steps):
        t = ts[i].unsqueeze(0).expand(n)
        t_next = ts[i + 1].unsqueeze(0).expand(n)
        xt = sample_step(
            xt,
            t,
            t_next,
            model,
            registry,
            schedules,
            observed,
            observed_mask,
            constraint_fns or [],
            guidance_scale_fn,
        )

    return decode_with_model(
        xt,
        model,
        registry,
        numerical_encoders,
        ordinal_cutpoints,
        nominal_index_maps or {},
    )
