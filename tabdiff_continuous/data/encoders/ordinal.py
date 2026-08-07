"""Ordinal encoder: categories -> continuous scalar latent via probit link."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm as sp_norm


def fit_ordinal_cutpoints(col: pd.Series) -> torch.Tensor:
    """Fit cumulative probit thresholds for an ordered categorical column."""
    if not hasattr(col, "cat"):
        raise ValueError("Ordinal columns must be pandas Categorical with ordered=True")
    if not col.cat.ordered:
        raise ValueError("Ordinal column must have ordered=True")

    categories = col.cat.categories.to_list()
    if len(categories) < 2:
        raise ValueError("Ordinal column must have at least 2 categories")

    counts = {cat: int((col == cat).sum()) for cat in categories}
    total = sum(counts.values())
    if total == 0:
        raise ValueError("Ordinal column has no non-null observations")

    cum_freq = np.cumsum([counts[cat] / total for cat in categories])
    # thresholds for categories[:-1], mapping to interior quantiles
    thresholds = []
    for freq in cum_freq[:-1]:
        freq = np.clip(freq, 1e-6, 1 - 1e-6)
        thresholds.append(sp_norm.ppf(freq))
    return torch.tensor(thresholds, dtype=torch.float32)


def encode_ordinal(col: pd.Series, theta: torch.Tensor) -> torch.Tensor:
    """Encode ordinal category into continuous scalar latent with within-bin variation."""
    if not hasattr(col, "cat"):
        raise ValueError("Ordinal columns must be pandas Categorical with ordered=True")
    if not col.cat.ordered:
        raise ValueError("Ordinal column must have ordered=True")

    categories = col.cat.categories.to_list()
    theta_np = theta.detach().cpu().numpy()
    lower = np.concatenate([[-6.0], theta_np])
    upper = np.concatenate([theta_np, [6.0]])

    out = np.zeros(len(col), dtype=np.float32)
    for idx, cat in enumerate(categories):
        mask = col == cat
        # Within-bin rank placement, then push through inverse-normal to get proper spacing.
        bin_mask = mask.to_numpy()
        n = int(bin_mask.sum())
        if n == 0:
            continue
        ranks = np.argsort(np.argsort(np.random.rand(n)))
        quantiles = (ranks + 0.5) / n
        bin_lower = lower[idx]
        bin_upper = upper[idx]
        bin_width = bin_upper - bin_lower
        # Mix a small amount of uniform jitter with the rank placement to avoid overfitting.
        eps = 0.05
        placed = (1 - eps) * quantiles + eps * np.random.rand(n)
        out[bin_mask] = bin_lower + placed * bin_width

    return torch.from_numpy(out).float()


def decode_ordinal(tensor: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """MAP decode scalar latent to category index via searchsorted."""
    theta_np = theta.detach().cpu().numpy()
    arr = tensor.detach().cpu().numpy()
    # searchsorted expects monotonically increasing thresholds; our theta are.
    idx = np.searchsorted(theta_np, arr, side="right")
    return torch.from_numpy(idx).long()
