"""Anchoring: overwrite observed cells with their noised value at the current t."""
from __future__ import annotations

import torch

from tabdiff_continuous.data.registry import ColumnRegistry
from tabdiff_continuous.diffusion.kernels import forward_kernel


def anchor_observed(
    xt: dict[str, torch.Tensor],
    observed: dict[str, torch.Tensor],
    observed_mask: dict[str, torch.Tensor],
    t: torch.Tensor,
    registry: ColumnRegistry,
    schedules: dict,
    nominal_embeddings: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Return xt with observed cells replaced by their forward-noised value."""
    from tabdiff_continuous.data.registry import ColumnType

    out: dict[str, torch.Tensor] = {}
    for col, x_obs in observed.items():
        spec = registry[col]
        schedule = schedules[col]
        sigma = schedule.sigma(t)

        is_nominal_index = spec.type == ColumnType.NOMINAL and x_obs.dtype in (torch.long, torch.int)
        if is_nominal_index:
            E = nominal_embeddings[col] if nominal_embeddings is not None else None
            if E is None:
                raise ValueError(f"Nominal column {col} requires embeddings to anchor indices")
            x_obs = E[x_obs.long()]
            sigma_t = sigma.view(-1, 1)
        else:
            sigma_t = sigma if x_obs.ndim == 1 else sigma.view(-1, 1)

        # Default to pure Gaussian for anchoring (observed values are clean targets).
        anchored = forward_kernel(x_obs, sigma_t, pi=1.0, nu=None)
        mask = observed_mask.get(col, torch.zeros(x_obs.size(0), dtype=torch.bool, device=x_obs.device))
        if is_nominal_index:
            mask = mask.unsqueeze(-1).expand_as(anchored)
        out[col] = torch.where(mask, anchored, xt[col])
    return out
