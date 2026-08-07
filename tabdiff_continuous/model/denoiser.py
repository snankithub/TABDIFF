"""Denoising transformer for mixed-type continuous tabular diffusion."""
from __future__ import annotations

import math

import torch
from torch import nn

from tabdiff_continuous.data.registry import ColumnRegistry, ColumnType
from tabdiff_continuous.model.embedding_table import NominalEmbedding


class _SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class Denoiser(nn.Module):
    """Per-column projection, shared transformer body, per-column regression heads."""

    def __init__(
        self,
        registry: ColumnRegistry,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.0,
        ema_decay: float = 0.999,
    ):
        super().__init__()
        self.registry = registry
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        self.in_proj = nn.ModuleDict()
        self.out_head = nn.ModuleDict()
        self.nominal_tables = nn.ModuleDict()

        for name, spec in registry.items():
            if spec.type in (ColumnType.NUMERICAL, ColumnType.ORDINAL):
                self.in_proj[name] = nn.Linear(1, embed_dim)
                self.out_head[name] = nn.Linear(hidden_dim, 1)
            elif spec.type == ColumnType.NOMINAL:
                assert spec.cardinality is not None and spec.embedding_dim is not None
                self.nominal_tables[name] = NominalEmbedding(
                    spec.cardinality, spec.embedding_dim, ema_decay=ema_decay
                )
                self.in_proj[name] = nn.Linear(spec.embedding_dim, embed_dim)
                self.out_head[name] = nn.Linear(hidden_dim, spec.embedding_dim)
            else:
                raise ValueError(f"Unsupported ColumnType: {spec.type}")

        self.time_embed = _SinusoidalTimeEmbed(embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Project transformer output to hidden_dim for the per-column heads.
        self.to_hidden = nn.Linear(embed_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        # Learnable positional encodings per column.
        n_cols = len(registry)
        self.col_embed = nn.Parameter(torch.randn(n_cols, embed_dim) * 0.02)
        self.col_index = {name: i for i, name in enumerate(registry.keys())}

    def forward(self, xt: dict[str, torch.Tensor], t: torch.Tensor) -> dict[str, torch.Tensor]:
        B = next(iter(xt.values())).size(0)
        device = next(iter(xt.values())).device

        time_feat = self.time_mlp(self.time_embed(t))

        tokens = []
        col_names = []
        for name, spec in self.registry.items():
            x = xt[name]
            if x.ndim == 1:
                x = x.unsqueeze(-1)
            proj = self.in_proj[name](x)  # (B, embed_dim)
            idx = self.col_index[name]
            proj = proj + self.col_embed[idx].unsqueeze(0)
            tokens.append(proj)
            col_names.append(name)

        tokens_tensor = torch.stack(tokens, dim=1)  # (B, C, E)
        # Transformer body.
        hidden = self.transformer(tokens_tensor)  # (B, C, E)
        # Add time conditioning globally.
        hidden = hidden + time_feat.unsqueeze(1)

        out: dict[str, torch.Tensor] = {}
        for i, name in enumerate(col_names):
            h = self.to_hidden(hidden[:, i, :])
            out[name] = self.out_head[name](h).squeeze(-1) if self.out_head[name].out_features == 1 else self.out_head[name](h)

        return out
