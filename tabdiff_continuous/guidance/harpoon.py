"""HARPOON constraint losses for tangential gradient guidance."""
from __future__ import annotations

from typing import Callable

import torch

from tabdiff_continuous.data.registry import ColumnRegistry
from tabdiff_continuous.model.denoiser import Denoiser


ConstraintFn = Callable[[dict[str, torch.Tensor]], torch.Tensor]


def range_constraint(
    x0_hat: dict[str, torch.Tensor],
    col: str,
    lower: float | None,
    upper: float | None,
) -> torch.Tensor:
    """Smooth hinge penalty enforcing lower <= x0_hat[col] <= upper."""
    x = x0_hat[col]
    loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
    if lower is not None:
        loss = loss + torch.relu(lower - x).pow(2).mean()
    if upper is not None:
        loss = loss + torch.relu(x - upper).pow(2).mean()
    return loss


def conjunctive_constraint(
    x0_hat: dict[str, torch.Tensor],
    nominal_col: str,
    target_category_embedding: torch.Tensor,
    numeric_col: str,
    threshold: float,
) -> torch.Tensor:
    """If nominal_col is target category, enforce numeric_col >= threshold."""
    E = target_category_embedding
    logits = -torch.cdist(x0_hat[nominal_col].unsqueeze(0), E.unsqueeze(0)).squeeze(0)
    prob = torch.softmax(logits, dim=-1)[:, 0]  # probability of target category.
    hinge = torch.relu(threshold - x0_hat[numeric_col])
    return (prob * hinge.pow(2)).mean()


def compute_guidance_correction(
    xt: dict[str, torch.Tensor],
    x0_hat: dict[str, torch.Tensor],
    constraints: list[ConstraintFn],
    observed_mask: dict[str, torch.Tensor],
    guidance_scale: float,
) -> dict[str, torch.Tensor]:
    """Backpropagate constraint loss wrt xt and subtract scaled gradient, masked to unobserved cells."""
    # Detach x0_hat inputs so gradients wrt xt flow through model's dependence.
    # We recompute x0_hat with xt requiring grad.
    for v in xt.values():
        v.requires_grad_(True)

    total = torch.tensor(0.0, device=next(iter(xt.values())).device)
    for fn in constraints:
        total = total + fn(x0_hat)

    grads = torch.autograd.grad(total, list(xt.values()), create_graph=False, allow_unused=True)
    correction: dict[str, torch.Tensor] = {}
    for col, g in zip(xt.keys(), grads):
        if g is None:
            g = torch.zeros_like(xt[col])
        mask = observed_mask.get(col, torch.zeros_like(xt[col], dtype=torch.bool))
        g = g.masked_fill(mask, 0.0)
        correction[col] = guidance_scale * g
    return correction
