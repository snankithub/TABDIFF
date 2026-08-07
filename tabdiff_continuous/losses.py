"""Loss functions for continuous tabular diffusion."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal, StudentT

from tabdiff_continuous.data.registry import ColumnRegistry, ColumnType
from tabdiff_continuous.diffusion.schedules import ColumnSchedule
from tabdiff_continuous.model.denoiser import Denoiser


def masked_l2(x0_hat: torch.Tensor, x0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = (x0_hat - x0) ** 2
    diff = diff[~mask]
    return diff.mean() if diff.numel() > 0 else torch.tensor(0.0, device=x0_hat.device, dtype=x0_hat.dtype)


def mixture_nll(
    x0_hat: torch.Tensor,
    x0: torch.Tensor,
    mask: torch.Tensor,
    schedule: ColumnSchedule,
    sigma_t: torch.Tensor,
) -> torch.Tensor:
    """Closed-form NLL for Gaussian/Student-t mixture."""
    pi = schedule.pi
    nu = schedule.get_nu()
    if pi is None or nu is None:
        return masked_l2(x0_hat, x0, mask)

    sigma = sigma_t if x0_hat.ndim == 1 else sigma_t.view(-1, 1)
    normal = Normal(x0_hat, sigma)
    student = StudentT(df=nu, loc=x0_hat, scale=sigma)

    log_prob_gauss = normal.log_prob(x0) + torch.log(pi)
    log_prob_student = student.log_prob(x0) + torch.log(1 - pi)

    stacked = torch.stack([log_prob_gauss, log_prob_student], dim=-1)
    log_p = torch.logsumexp(stacked, dim=-1)
    nll = -log_p
    nll = nll[~mask]
    return nll.mean() if nll.numel() > 0 else torch.tensor(0.0, device=x0_hat.device, dtype=x0_hat.dtype)


def rounding_loss(
    x0_hat: torch.Tensor,
    true_category_idx: torch.Tensor,
    E_target: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy on negative distances to EMA target embeddings."""
    dist = torch.cdist(x0_hat.unsqueeze(0), E_target.unsqueeze(0)).squeeze(0)
    return nn.functional.cross_entropy(-dist, true_category_idx)


def repulsion_loss(E_live: torch.Tensor, margin: float) -> torch.Tensor:
    """Push live embeddings apart."""
    pairwise = torch.cdist(E_live, E_live)
    # Exclude diagonal.
    eye = torch.eye(pairwise.size(0), device=E_live.device, dtype=torch.bool)
    pairwise = pairwise.masked_fill(eye, float("inf"))
    violations = (margin - pairwise).clamp(min=0.0)
    return violations.pow(2).mean()


def total_loss(
    x0_hat: dict[str, torch.Tensor],
    x0: dict[str, torch.Tensor],
    mask: dict[str, torch.Tensor],
    true_category_idx: dict[str, torch.Tensor],
    registry: ColumnRegistry,
    schedules: dict[str, ColumnSchedule],
    model: Denoiser,
    lambda_repel: float,
    margin: float,
    t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Aggregate per-column losses.

    Args:
        t: diffusion timestep used to create the noisy batch. Required for the
           mixture NLL so the loss is evaluated at the noise level seen by the model.
    """
    total = torch.tensor(0.0, device=next(iter(x0_hat.values())).device)
    for col, spec in registry.items():
        m = mask.get(col, torch.zeros_like(x0_hat[col], dtype=torch.bool))
        if spec.type == ColumnType.NOMINAL:
            loss = rounding_loss(x0_hat[col], true_category_idx[col], model.nominal_tables[col].E_target)
            loss = loss + lambda_repel * repulsion_loss(model.nominal_tables[col].E_live, margin)
            total = total + loss
        elif spec.type == ColumnType.NUMERICAL and spec.heavy_tailed:
            sigma_t = schedules[col].sigma(t) if t is not None else schedules[col].sigma(torch.rand(x0_hat[col].size(0), device=x0_hat[col].device))
            total = total + mixture_nll(x0_hat[col], x0[col], m, schedules[col], sigma_t)
        else:
            total = total + masked_l2(x0_hat[col], x0[col], m)
    return total
