"""Learned nominal embedding table with EMA target buffer and repulsion-ready init."""
from __future__ import annotations

import math

import torch
from torch import nn


def _well_separated_init(cardinality: int, dim: int) -> torch.Tensor:
    """Initialize category embeddings to be well-separated."""
    if dim >= cardinality:
        # Orthogonal initialization via QR of a random matrix.
        m = torch.randn(dim, cardinality, dtype=torch.float32)
        q, _ = torch.linalg.qr(m)
        # q shape (dim, cardinality); take first cardinality columns if dim > card.
        return q[:, :cardinality].t().contiguous()

    # Simplex equiangular tight frame (ETF) for dim < cardinality.
    # Use first dim axes of a (cardinality, cardinality) symmetric simplex and truncate.
    I = torch.eye(cardinality, dtype=torch.float32)
    J = torch.ones_like(I) / cardinality
    M = I - J
    # First dim eigen-directions of the centered identity give equiangular vectors.
    vals, vecs = torch.linalg.eigh(M)
    # Take largest dim eigenvectors.
    idx = torch.argsort(vals, descending=True)[:dim]
    vecs = vecs[:, idx]  # (cardinality, dim)
    # Normalize to unit length; pairwise inner product is -1/(C-1).
    vecs = vecs / (vecs.norm(dim=1, keepdim=True).clamp(min=1e-6))
    return vecs


class NominalEmbedding(nn.Module):
    """Live embedding table + EMA target buffer for nominal categories."""

    def __init__(self, cardinality: int, dim: int, ema_decay: float = 0.999):
        super().__init__()
        self.cardinality = cardinality
        self.dim = dim
        self.ema_decay = ema_decay

        E_live = _well_separated_init(cardinality, dim)
        self.E_live = nn.Parameter(E_live)
        self.register_buffer("E_target", E_live.clone())

    @torch.no_grad()
    def update_target(self):
        self.E_target.mul_(self.ema_decay).add_(self.E_live, alpha=1.0 - self.ema_decay)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Forward uses live table for network training path."""
        return self.E_live[indices]
