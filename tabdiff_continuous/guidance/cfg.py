"""Classifier-free guidance for conditional generation without per-cell anchors."""
from __future__ import annotations

import torch

from tabdiff_continuous.data.registry import ColumnRegistry
from tabdiff_continuous.model.denoiser import Denoiser


def cfg_step(
    model: Denoiser,
    xt: dict[str, torch.Tensor],
    t: torch.Tensor,
    cond_inputs: dict[str, torch.Tensor],
    guidance_scale: float,
) -> dict[str, torch.Tensor]:
    """Run conditional and unconditional model passes and combine them."""
    x0_hat_cond = model({**xt, **cond_inputs}, t)
    # Build unconditional batch by replacing conditional columns with learned null tokens.
    x0_hat_uncond = model(xt, t)

    out: dict[str, torch.Tensor] = {}
    for col in xt.keys():
        out[col] = x0_hat_uncond[col] + guidance_scale * (x0_hat_cond[col] - x0_hat_uncond[col])
    return out
