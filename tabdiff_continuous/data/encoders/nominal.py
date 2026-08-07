"""Nominal encoder: build category -> integer index only."""
from __future__ import annotations

import pandas as pd


def build_index(col: pd.Series) -> dict[str, int]:
    """Return category -> integer index mapping."""
    cats = sorted(col.dropna().unique().astype(str).tolist())
    return {cat: i for i, cat in enumerate(cats)}
