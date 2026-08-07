import pytest
import torch

from tabdiff_continuous.diffusion.schedules import ColumnSchedule


def test_sigma_monotonic():
    for rho in [1.0, 7.0, 0.5, 12.0]:
        sched = ColumnSchedule(0.002, 80.0)
        sched.rho.data = torch.tensor(rho)
        t = torch.linspace(0, 1, 100)
        s = sched.sigma(t)
        assert torch.all(s[1:] >= s[:-1] - 1e-6)


def test_pi_constrained():
    sched = ColumnSchedule(0.002, 80.0, heavy_tailed=True)
    opt = torch.optim.SGD(sched.parameters(), lr=1.0)
    for _ in range(20):
        pi = sched.pi
        loss = (pi - 0.2) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert 0.0 < sched.pi.item() < 1.0
