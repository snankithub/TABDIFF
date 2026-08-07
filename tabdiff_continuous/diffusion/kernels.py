"""Forward diffusion kernels: Gaussian or Gaussian/Student-t mixture."""
from __future__ import annotations

import torch
from torch.distributions import Chi2

from tabdiff_continuous.data.registry import ColumnRegistry, ColumnType
from tabdiff_continuous.diffusion.schedules import ColumnSchedule

MISSING_PLACEHOLDER = 0.0


def forward_kernel(
    x0: torch.Tensor,
    sigma_t: torch.Tensor,
    pi: float,
    nu: float | None,
) -> torch.Tensor:
    """Add diffusion noise to x0.

    Args:
        x0: clean tensor of shape (..., D).
        sigma_t: noise scale, broadcastable to x0.
        pi: mixture weight for Gaussian branch; ignored if nu is None.
        nu: Student-t degrees of freedom; None means pure Gaussian.
    """
    z = torch.randn_like(x0)
    if nu is None:
        return x0 + sigma_t * z

    shape = x0.shape
    gaussian_branch = torch.rand(shape[0], *([1] * (x0.ndim - 1)), device=x0.device) < pi
    w = Chi2(torch.tensor(nu)).sample(shape).to(x0.device)
    s = torch.where(gaussian_branch.expand(shape), torch.ones_like(w), torch.sqrt(nu / w.clamp(min=1e-6)))
    return x0 + sigma_t * s * z


def forward_process(
    batch: dict[str, torch.Tensor],
    mask: dict[str, torch.Tensor],
    t: torch.Tensor,
    registry: ColumnRegistry,
    schedules: dict[str, ColumnSchedule],
    nominal_embeddings: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Apply forward kernel per column, preserving structurally missing cells.

    If nominal_embeddings is provided, integer-index nominal x0 is expanded via E_live.
    """
    out: dict[str, torch.Tensor] = {}
    for col, x0 in batch.items():
        spec = registry[col]
        schedule = schedules[col]
        sigma = schedule.sigma(t)

        if spec.type == ColumnType.NUMERICAL and spec.heavy_tailed:
            pi = schedule.pi.item() if schedule.pi is not None else 1.0
            nu = schedule.get_nu()
        else:
            pi = 1.0
            nu = None

        # Ensure sigma broadcasts: scalar columns are (B,); nominal are (B, E).
        if x0.ndim == 1:
            sigma_t = sigma
        else:
            sigma_t = sigma.view(-1, 1)

        # For nominal columns, x0 in batch may be integer indices; look up embeddings first.
        is_nominal_index = spec.type == ColumnType.NOMINAL and x0.dtype in (torch.long, torch.int)
        if is_nominal_index:
            E = nominal_embeddings[col] if nominal_embeddings is not None else None
            if E is None:
                raise ValueError(f"Nominal column {col} requires embeddings to forward-process indices")
            x0 = E[x0.long()]
            sigma_t = sigma.view(-1, 1)

        noisy = forward_kernel(x0, sigma_t, pi, nu)
        if is_nominal_index:
            # Original mask is (B,) but x0 became (B,E); expand mask.
            miss = mask.get(col, torch.zeros(x0.size(0), dtype=torch.bool, device=x0.device))
            miss = miss.unsqueeze(-1).expand_as(noisy)
        else:
            miss = mask.get(col, torch.zeros_like(x0, dtype=torch.bool))
        noisy = torch.where(miss, torch.tensor(MISSING_PLACEHOLDER, dtype=x0.dtype, device=x0.device), noisy)
        out[col] = noisy
    return out
