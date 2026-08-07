"""Diffusion sampler for continuous tabular diffusion."""
from __future__ import annotations

from typing import Callable

import torch

from tabdiff_continuous.data.registry import ColumnRegistry, ColumnType
from tabdiff_continuous.diffusion.kernels import forward_kernel, forward_process
from tabdiff_continuous.diffusion.schedules import ColumnSchedule
from tabdiff_continuous.guidance.anchoring import anchor_observed
from tabdiff_continuous.guidance.harpoon import compute_guidance_correction
from tabdiff_continuous.model.denoiser import Denoiser


def sample_step(
    xt: dict[str, torch.Tensor],
    t: torch.Tensor,
    t_next: torch.Tensor,
    model: Denoiser,
    registry: ColumnRegistry,
    schedules: dict[str, ColumnSchedule],
    observed: dict[str, torch.Tensor],
    observed_mask: dict[str, torch.Tensor],
    constraint_fns: list[Callable],
    guidance_scale_fn: Callable[[torch.Tensor], float],
) -> dict[str, torch.Tensor]:
    """One sampler step: anchor -> guide -> denoise."""
    # Provide nominal embeddings for index-valued batches.
    nominal_embeddings = {
        col: model.nominal_tables[col].E_live
        for col, spec in registry.items()
        if spec.type == ColumnType.NOMINAL
    }

    # 1. Anchor observed cells.
    xt = anchor_observed(xt, observed, observed_mask, t, registry, schedules, nominal_embeddings)

    # 2. HARPOON tangential guidance.
    x0_hat = model(xt, t)
    scale = guidance_scale_fn(t)
    if constraint_fns and scale > 0.0:
        correction = compute_guidance_correction(xt, x0_hat, constraint_fns, observed_mask, scale)
        for col in xt:
            xt[col] = xt[col] - correction[col]
        # Recompute x0_hat on corrected xt for denoising step.
        x0_hat = model(xt, t)

    # 3. Denoise with churn + Heun/EDM second-order step.
    return _heun_step(xt, x0_hat, t, t_next, model, registry, schedules)


def _heun_step(
    xt: dict[str, torch.Tensor],
    x0_hat: dict[str, torch.Tensor],
    t: torch.Tensor,
    t_next: torch.Tensor,
    model: Denoiser,
    registry: ColumnRegistry,
    schedules: dict[str, ColumnSchedule],
) -> dict[str, torch.Tensor]:
    """Heun/EDM second-order integration with churn renoise."""
    device = next(iter(xt.values())).device

    # Churn: EDM-style stochastic renoise using an increased noise level sigma_hat.
    # The increment (sigma_hat - sigma) is what gets added on top of the already-noised xt.
    S_churn = 0.0  # set to >0 to enable stochastic churn; 0 gives deterministic Heun.
    S_min = 0.0
    S_max = float("inf")
    S_noise = 1.0

    churned: dict[str, torch.Tensor] = {}
    for col, spec in registry.items():
        schedule = schedules[col]
        sigma = schedule.sigma(t)
        sigma_t = sigma if xt[col].ndim == 1 else sigma.view(-1, 1)

        # Compute churned sigma_hat.
        gamma = (
            S_churn / 1000
            if (S_min <= sigma_t).any() and (sigma_t <= S_max).any()
            else torch.zeros_like(sigma_t)
        )
        sigma_hat = sigma_t + gamma * sigma_t
        sigma_delta = (sigma_hat ** 2 - sigma_t ** 2).clamp(min=0.0).sqrt()

        if spec.type == ColumnType.NUMERICAL and spec.heavy_tailed:
            pi = schedule.pi.item() if schedule.pi is not None else 1.0
            nu = schedule.get_nu()
        else:
            pi = 1.0
            nu = None

        churned[col] = forward_kernel(xt[col], sigma_delta, pi, nu)

    x0_hat2 = model(churned, t)

    # Probability-flow ODE velocity: d_xt = (xt - x0_hat) / sigma.
    denom_t = t.clamp(min=1e-6)

    out: dict[str, torch.Tensor] = {}
    for col in xt.keys():
        v1 = (xt[col] - x0_hat[col]) / denom_t.view(-1, 1) if xt[col].ndim > 1 else (xt[col] - x0_hat[col]) / denom_t
        v2 = (churned[col] - x0_hat2[col]) / denom_t.view(-1, 1) if xt[col].ndim > 1 else (churned[col] - x0_hat2[col]) / denom_t
        v_avg = 0.5 * (v1 + v2)
        delta = (t_next - t).view(-1, 1) if xt[col].ndim > 1 else (t_next - t)
        out[col] = xt[col] + delta * v_avg

    return out
