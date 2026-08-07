"""Per-column diffusion noise schedules."""
from __future__ import annotations

import math

import torch
from torch import nn


class ColumnSchedule(nn.Module):
    """One schedule per column; sigma(t) = (a + t*(b-a))**rho."""

    def __init__(
        self,
        sigma_min: float,
        sigma_max: float,
        heavy_tailed: bool = False,
        pi_logit_init: float = 2.0,
        nu_mode: str = "fixed_grid",
        nu_grid: list[float] | None = None,
        fixed_nu: float | None = None,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.heavy_tailed = heavy_tailed
        self.rho = nn.Parameter(torch.tensor(7.0, dtype=torch.float32))

        if heavy_tailed:
            self.pi_logit = nn.Parameter(torch.tensor(pi_logit_init, dtype=torch.float32))
            self.nu_mode = nu_mode
            if nu_mode == "learned":
                self.nu = nn.Parameter(torch.tensor(5.0, dtype=torch.float32))
            elif nu_mode == "fixed_grid":
                nu_grid = nu_grid or [3.0, 5.0, 10.0]
                self.register_buffer("nu_grid", torch.tensor(nu_grid, dtype=torch.float32))
                # Scalar selection weight, init near middle of grid.
                self.register_buffer("_nu_index", torch.tensor(1.0, dtype=torch.float32))
                if fixed_nu is not None:
                    self._nu_index = torch.tensor(
                        float(nu_grid.index(fixed_nu)) if fixed_nu in nu_grid else 1.0,
                        dtype=torch.float32,
                    )
                self.nu = None
            else:
                raise ValueError(f"Unknown nu_mode: {nu_mode}")
        else:
            self.pi_logit = None
            self.nu = None
            self.nu_mode = None

    @property
    def pi(self) -> torch.Tensor | None:
        if self.pi_logit is None:
            return None
        return torch.sigmoid(self.pi_logit)

    def get_nu(self) -> float | None:
        if not self.heavy_tailed:
            return None
        if self.nu_mode == "learned":
            assert isinstance(self.nu, nn.Parameter)
            return max(2.1, float(self.nu.detach().clamp(min=2.1)))
        # fixed_grid: snap to nearest grid entry.
        grid = self.nu_grid
        idx = int(torch.round(self._nu_index).item())
        idx = max(0, min(len(grid) - 1, idx))
        return float(grid[idx])

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        """Compute sigma(t) with power-mean exponent rho."""
        rho = self.rho.abs().clamp(min=0.1, max=20.0)
        a = self.sigma_min ** (1.0 / rho)
        b = self.sigma_max ** (1.0 / rho)
        inner = a + t.clamp(0.0, 1.0) * (b - a)
        return inner.clamp(min=0.0) ** rho
