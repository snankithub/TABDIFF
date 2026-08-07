import numpy as np
import pytest
import torch

from tabdiff_continuous.data.registry import ColumnRegistry, ColumnSpec, ColumnType
from tabdiff_continuous.diffusion.kernels import forward_kernel, forward_process, MISSING_PLACEHOLDER
from tabdiff_continuous.diffusion.schedules import ColumnSchedule


def test_forward_kernel_pure_gaussian():
    torch.manual_seed(0)
    x0 = torch.randn(1000)
    sigma = torch.tensor(0.5)
    out = forward_kernel(x0, sigma, pi=1.0, nu=None)
    # Mean and variance should match x0 + sigma * N(0,1).
    assert torch.allclose(out.mean(), x0.mean(), atol=0.05)
    empirical_var = (out - x0).pow(2).mean()
    assert torch.allclose(empirical_var, sigma**2, atol=0.1)


def test_forward_kernel_mixture_heavier_tails():
    torch.manual_seed(0)
    x0 = torch.zeros(10000)
    sigma = torch.tensor(1.0)
    gauss = forward_kernel(x0, sigma, pi=1.0, nu=None)
    mixture = forward_kernel(x0, sigma, pi=0.3, nu=3.0)
    # Student-t component gives higher excess kurtosis.
    def excess_kurtosis(x):
        x = x.numpy()
        return ((x - x.mean()) ** 4).mean() / ((x - x.mean()) ** 2).mean() ** 2 - 3.0

    gk = excess_kurtosis(gauss)
    mk = excess_kurtosis(mixture)
    assert mk > gk + 0.5, f"mixture kurtosis {mk} not sufficiently above gaussian {gk}"


def test_forward_process_preserves_missing():
    registry = ColumnRegistry({
        "num": ColumnSpec("num", ColumnType.NUMERICAL),
        "ord": ColumnSpec("ord", ColumnType.ORDINAL, cardinality=3),
    })
    schedules = {
        "num": ColumnSchedule(0.002, 1.0),
        "ord": ColumnSchedule(0.002, 1.0),
    }
    batch = {"num": torch.randn(10), "ord": torch.randn(10)}
    mask = {"num": torch.tensor([False] * 5 + [True] * 5), "ord": torch.zeros(10, dtype=torch.bool)}
    t = torch.rand(10)
    out = forward_process(batch, mask, t, registry, schedules)
    assert torch.all(out["num"][mask["num"]] == MISSING_PLACEHOLDER)
    assert not torch.all(out["num"][:5] == MISSING_PLACEHOLDER)
