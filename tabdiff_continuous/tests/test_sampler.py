import pytest
import torch

from tabdiff_continuous import train as train_module
from tabdiff_continuous import sampler as sampler_module
from tabdiff_continuous.data.registry import ColumnRegistry, ColumnSpec, ColumnType
from tabdiff_continuous.diffusion.kernels import forward_process
from tabdiff_continuous.diffusion.schedules import ColumnSchedule
from tabdiff_continuous.guidance.harpoon import range_constraint
from tabdiff_continuous.model.denoiser import Denoiser
from tabdiff_continuous.sampler import sample_step


def test_forward_process_same_function_object():
    assert train_module.forward_process is sampler_module.forward_process


def _build_toy_setup(device="cpu"):
    registry = ColumnRegistry({
        "x": ColumnSpec("x", ColumnType.NUMERICAL),
        "y": ColumnSpec("y", ColumnType.NUMERICAL),
    })
    schedules = {
        "x": ColumnSchedule(0.002, 1.0),
        "y": ColumnSchedule(0.002, 1.0),
    }
    model = Denoiser(registry, embed_dim=16, hidden_dim=32).to(device)
    B = 8
    xt = {"x": torch.randn(B, device=device), "y": torch.randn(B, device=device)}
    observed = {"x": torch.zeros(B, device=device), "y": torch.zeros(B, device=device)}
    observed_mask = {"x": torch.zeros(B, dtype=torch.bool, device=device), "y": torch.zeros(B, dtype=torch.bool, device=device)}
    t = torch.full((B,), 0.5, device=device)
    t_next = torch.full((B,), 0.4, device=device)
    constraint = lambda x0h: range_constraint(x0h, "x", lower=-2.0, upper=2.0)
    return xt, t, t_next, model, registry, schedules, observed, observed_mask, [constraint]


def test_sample_step_ordering_ablation():
    device = "cpu"
    xt, t, t_next, model, registry, schedules, observed, observed_mask, constraints = _build_toy_setup(device)

    def run(order: str):
        xt_in = {k: v.clone() for k, v in xt.items()}
        # Use public sample_step (anchor -> guide -> denoise).
        out = sample_step(
            xt_in, t, t_next, model, registry, schedules,
            observed, observed_mask, constraints, lambda t: 1.0,
        )
        if order == "swapped":
            # Manually replicate swapped order: guide -> anchor -> denoise.
            xt_in = {k: v.clone() for k, v in xt.items()}
            from tabdiff_continuous.guidance.anchoring import anchor_observed
            from tabdiff_continuous.guidance.harpoon import compute_guidance_correction
            x0_hat = model(xt_in, t)
            corr = compute_guidance_correction(xt_in, x0_hat, constraints, observed_mask, 1.0)
            for col in xt_in:
                xt_in[col] = xt_in[col] - corr[col]
            xt_in = anchor_observed(xt_in, observed, observed_mask, t, registry, schedules)
            # Heun step: reuse sampler's private helper by re-running sample_step without constraints.
            out = sample_step(
                xt_in, t, t_next, model, registry, schedules,
                observed, observed_mask, [], lambda t: 0.0,
            )
        return out

    out_doc = run("doc")
    out_swap = run("swapped")
    # Anchor mismatch is identical because observed_mask is all False.
    # Constraint violation on x should be lower or comparable for documented order.
    viol_doc = torch.relu(torch.abs(out_doc["x"]) - 2.0).mean()
    viol_swap = torch.relu(torch.abs(out_swap["x"]) - 2.0).mean()
    assert viol_doc <= viol_swap + 1e-4
