"""Numerical encoder wrapping sklearn QuantileTransformer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer


class NumericalEncoder:
    def __init__(self, n_quantiles: int = 1000, output_distribution: str = "normal"):
        self._qt = QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution=output_distribution,
            random_state=0,
            subsample=None,
        )
        self._mean = 0.0
        self._std = 1.0

    def fit(self, col: pd.Series):
        vals = col.dropna().to_numpy(dtype=np.float32).reshape(-1, 1)
        self._qt.fit(vals)
        transformed = self._qt.transform(vals).ravel()
        self._mean = float(np.mean(transformed))
        self._std = float(np.std(transformed)) or 1.0

    def transform(self, col: pd.Series) -> torch.Tensor:
        vals = col.to_numpy(dtype=np.float32)
        out = self._qt.transform(vals.reshape(-1, 1)).ravel()
        out = (out - self._mean) / self._std
        return torch.from_numpy(out).float()

    def inverse_transform(self, tensor: torch.Tensor) -> torch.Tensor:
        arr = tensor.detach().cpu().numpy()
        arr = arr * self._std + self._mean
        out = self._qt.inverse_transform(arr.reshape(-1, 1)).ravel()
        return torch.from_numpy(out).float()

    def state_dict(self) -> dict:
        return {
            "n_quantiles": self._qt.n_quantiles,
            "output_distribution": self._qt.output_distribution,
            "random_state": self._qt.random_state,
            "quantiles": self._qt.quantiles_,
            "references": self._qt.references_,
            "mean": self._mean,
            "std": self._std,
        }

    def load_state_dict(self, state: dict):
        self._qt = QuantileTransformer(
            n_quantiles=state["n_quantiles"],
            output_distribution=state["output_distribution"],
            random_state=state["random_state"],
            subsample=None,
        )
        self._qt.quantiles_ = state["quantiles"]
        self._qt.references_ = state["references"]
        self._mean = state["mean"]
        self._std = state["std"]
