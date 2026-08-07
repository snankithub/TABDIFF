import numpy as np
import pandas as pd
import pytest

from tabdiff_continuous.data.registry import classify_columns, ColumnType


def test_classify_columns():
    rng = np.random.default_rng(42)
    n = 1000
    heavy = rng.standard_t(df=2, size=n) * 2.0
    light = rng.normal(0, 1, n)
    ordinal = pd.Categorical.from_codes(
        rng.integers(0, 4, n),
        categories=["low", "medium", "high", "severe"],
        ordered=True,
    )
    nominal = pd.Series(rng.choice([f"cat_{i}" for i in range(25)], n))

    df = pd.DataFrame({
        "heavy": heavy,
        "light": light,
        "ordinal": ordinal,
        "nominal": nominal,
    })

    reg = classify_columns(df, ordinal_columns={"ordinal"}, tail_threshold=3.0)

    assert reg["heavy"].type == ColumnType.NUMERICAL
    assert reg["heavy"].heavy_tailed is True
    assert reg["light"].type == ColumnType.NUMERICAL
    assert reg["light"].heavy_tailed is False
    assert reg["ordinal"].type == ColumnType.ORDINAL
    assert reg["ordinal"].cardinality == 4
    assert reg["nominal"].type == ColumnType.NOMINAL
    assert reg["nominal"].cardinality == 25
    assert reg["nominal"].embedding_dim > 0
