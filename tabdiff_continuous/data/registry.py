"""Column type registry and classification."""
from __future__ import annotations

from enum import Enum
from dataclasses import dataclass

import pandas as pd
import numpy as np
import torch


class ColumnType(Enum):
    NUMERICAL = "numerical"
    ORDINAL = "ordinal"
    NOMINAL = "nominal"


@dataclass
class ColumnSpec:
    name: str
    type: ColumnType
    cardinality: int | None = None
    heavy_tailed: bool = False
    embedding_dim: int | None = None


ColumnRegistry = dict[str, ColumnSpec]


def default_embedding_dim_fn(cardinality: int) -> int:
    return min(50, max(1, round(cardinality**0.25 * 8)))


def classify_columns(
    df: pd.DataFrame,
    ordinal_columns: set[str] | None = None,
    tail_threshold: float = 3.0,
    embedding_dim_fn: callable | None = None,
) -> ColumnRegistry:
    """Classify DataFrame columns into NUMERICAL, ORDINAL, NOMINAL.

    Args:
        df: input data frame.
        ordinal_columns: names of columns to treat as ordinal.
        tail_threshold: excess kurtosis threshold for heavy-tailed numeric columns.
        embedding_dim_fn: callable mapping cardinality -> nominal embedding dim.
    """
    ordinal_columns = set(ordinal_columns or set())
    embedding_dim_fn = embedding_dim_fn or default_embedding_dim_fn
    registry: ColumnRegistry = {}

    for col in df.columns:
        series = df[col]
        if col in ordinal_columns:
            cats = series.dropna().unique()
            registry[col] = ColumnSpec(
                name=col,
                type=ColumnType.ORDINAL,
                cardinality=len(cats),
            )
        elif pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            kurt = float(pd.Series(non_null).kurtosis())
            if pd.isna(kurt):
                kurt = 0.0
            heavy = kurt > tail_threshold
            registry[col] = ColumnSpec(
                name=col,
                type=ColumnType.NUMERICAL,
                heavy_tailed=heavy,
            )
        else:
            cats = series.dropna().unique()
            cardinality = len(cats)
            registry[col] = ColumnSpec(
                name=col,
                type=ColumnType.NOMINAL,
                cardinality=cardinality,
                embedding_dim=embedding_dim_fn(cardinality),
            )

    return registry


def registry_to_state(registry: ColumnRegistry) -> dict:
    """Serialize registry to a plain dict for checkpoints."""
    return {
        name: {
            "name": spec.name,
            "type": spec.type.value,
            "cardinality": spec.cardinality,
            "heavy_tailed": spec.heavy_tailed,
            "embedding_dim": spec.embedding_dim,
        }
        for name, spec in registry.items()
    }


def registry_from_state(state: dict) -> ColumnRegistry:
    """Deserialize registry from a plain dict."""
    registry: ColumnRegistry = {}
    for name, d in state.items():
        registry[name] = ColumnSpec(
            name=d["name"],
            type=ColumnType(d["type"]),
            cardinality=d.get("cardinality"),
            heavy_tailed=d.get("heavy_tailed", False),
            embedding_dim=d.get("embedding_dim"),
        )
    return registry
