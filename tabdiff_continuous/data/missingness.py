"""Extract structural missingness masks from raw data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def extract_missingness(df: pd.DataFrame) -> dict[str, torch.Tensor]:
    """Return one bool tensor per column, True where raw value is null."""
    mask: dict[str, torch.Tensor] = {}
    for col in df.columns:
        mask[col] = torch.from_numpy(np.array(df[col].isna().to_numpy(), copy=True)).bool()
    return mask
