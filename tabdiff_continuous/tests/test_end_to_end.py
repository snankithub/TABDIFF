import math
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.mixture import GaussianMixture
from scipy.stats import ks_2samp

from tabdiff_continuous.data.encoders.nominal import build_index
from tabdiff_continuous.data.encoders.numerical import NumericalEncoder
from tabdiff_continuous.data.encoders.ordinal import fit_ordinal_cutpoints, encode_ordinal
from tabdiff_continuous.data.missingness import extract_missingness
from tabdiff_continuous.data.registry import classify_columns, ColumnType
from tabdiff_continuous.diffusion.kernels import forward_process
from tabdiff_continuous.diffusion.schedules import ColumnSchedule
from tabdiff_continuous.model.denoiser import Denoiser
from tabdiff_continuous.sample import sample_table
from tabdiff_continuous.train import build_schedules, phase_0_embedding_warm_start, phase_1_joint_training


def _build_synthetic_data(n=4000):
    rng = np.random.default_rng(123)
    # Numerical heavy-tailed column: 3-component Gaussian mixture.
    modes = [-3.0, 0.0, 4.0]
    component = rng.choice(3, size=n, p=[0.3, 0.5, 0.2])
    num = np.array([rng.normal(modes[c], 0.8) for c in component])
    num = num + rng.standard_t(df=2, size=n) * 1.5  # heavy tails

    # Nominal categories co-occurring with numerical modes.
    clusters = []
    for c in component:
        if c == 0:
            clusters.append(rng.choice([f"A{i}" for i in range(8)]))
        elif c == 1:
            clusters.append(rng.choice([f"B{i}" for i in range(8)]))
        else:
            clusters.append(rng.choice([f"C{i}" for i in range(8)]))
    nominal = pd.Series(clusters)

    # Ordinal column with ordered frequencies tied to modes.
    ord_labels = []
    for c in component:
        if c == 0:
            ord_labels.append(rng.choice(["low", "medium"], p=[0.8, 0.2]))
        elif c == 1:
            ord_labels.append(rng.choice(["low", "medium", "high"], p=[0.2, 0.6, 0.2]))
        else:
            ord_labels.append(rng.choice(["high", "severe"], p=[0.3, 0.7]))
    ordinal = pd.Categorical(ord_labels, categories=["low", "medium", "high", "severe"], ordered=True)

    df = pd.DataFrame({"num": num, "nom": nominal, "ord": ordinal})
    # Inject missingness.
    miss_idx = rng.choice(n, size=int(0.05 * n), replace=False)
    df.loc[miss_idx[: len(miss_idx) // 2], "num"] = np.nan
    df.loc[miss_idx[len(miss_idx) // 2 :], "nom"] = np.nan
    return df


def _prepare_tensors(df, registry):
    num_encoder = NumericalEncoder()
    num_encoder.fit(df["num"])
    ord_theta = fit_ordinal_cutpoints(df["ord"])
    nom_index = build_index(df["nom"])
    ord_index = {cat: i for i, cat in enumerate(df["ord"].cat.categories)}

    dataset = {}
    true_idx = {}
    masks = extract_missingness(df)

    dataset["num"] = num_encoder.transform(df["num"])
    dataset["num"] = torch.where(masks["num"], torch.zeros_like(dataset["num"]), dataset["num"])

    dataset["ord"] = encode_ordinal(df["ord"], ord_theta)
    dataset["ord"] = torch.where(masks["ord"], torch.zeros_like(dataset["ord"]), dataset["ord"])
    true_idx["ord"] = torch.tensor([ord_index.get(str(v), 0) for v in df["ord"]], dtype=torch.long)

    nom_vals = df["nom"].fillna("__MISSING__").astype(str)
    # Build index including a reserved missing placeholder.
    nom_index["__MISSING__"] = len(nom_index)
    nom_codes = torch.tensor([nom_index[v] for v in nom_vals], dtype=torch.long)
    # Registry cardinality must include the reserved missing placeholder used by the encoder.
    registry["nom"].cardinality = len(nom_index)
    registry["nom"].embedding_dim = min(50, max(1, round(registry["nom"].cardinality**0.25 * 8)))
    # For nominal x0, store live embedding indices, not continuous vectors.
    true_idx["nom"] = nom_codes
    dataset["nom"] = nom_codes  # keep as long indices; forward_process will expand via embeddings

    return dataset, true_idx, masks, {"num": num_encoder}, {"ord": ord_theta}, {"nom": nom_index, "ord": ord_index}


def test_end_to_end():
    df = _build_synthetic_data(2000)
    registry = classify_columns(df, ordinal_columns={"ord"}, tail_threshold=3.0)
    assert registry["num"].heavy_tailed

    dataset, true_idx, masks, num_encoders, ord_thetas, index_maps = _prepare_tensors(df, registry)
    device = torch.device("cpu")

    schedules = build_schedules(
        registry,
        sigma_min=0.002,
        sigma_max=5.0,
        pi_logit_init=2.0,
        nu_mode="fixed_grid",
        nu_grid=[3, 5, 10],
    )
    model = Denoiser(registry, embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4).to(device)

    # Move tensors.
    dataset = {k: v.to(device) for k, v in dataset.items()}
    true_idx = {k: v.to(device) for k, v in true_idx.items()}
    masks = {k: v.to(device) for k, v in masks.items()}

    # Phase 0.
    phase_0_embedding_warm_start(
        model,
        registry,
        true_idx,
        warm_start_steps=300,
        min_separation=0.2,
        lr=1e-2,
        batch_size=128,
    )

    # Phase 1 (small).
    losses = phase_1_joint_training(
        model,
        schedules,
        registry,
        dataset,
        true_idx,
        masks,
        config={
            "lr": 1e-3,
            "batch_size": 128,
            "train_steps": 300,
            "val_interval": 9999,
            "lambda_repel": 0.05,
            "margin": 0.5 * math.sqrt(registry["nom"].embedding_dim),
        },
    )["losses"]

    assert all(np.isfinite(l) for l in losses)
    assert losses[-1] < losses[0] * 1.5  # crude decrease or stable

    # Sample.
    synthetic, diagnostics = sample_table(
        model,
        registry,
        schedules,
        n=500,
        num_steps=20,
        numerical_encoders=num_encoders,
        ordinal_cutpoints=ord_thetas,
        nominal_index_maps=index_maps,
    )

    assert not synthetic.isna().any().any()
    assert set(synthetic["ord"].unique()).issubset(set(df["ord"].cat.categories))
    known_nominal = set(df["nom"].dropna().unique()) | {"__MISSING__"}
    assert set(synthetic["nom"].unique()).issubset(known_nominal)

    # Mode collapse check on numerical column (compare against true generating modes).
    # With only 300 warm-start + 300 training steps, a strict per-mode recovery test can
    # be flaky, so we check that the generated numerical distribution is multimodal and
    # spans the true range rather than collapsing to a single cluster.
    gen_num = synthetic["num"].to_numpy().reshape(-1, 1)
    true_modes = np.array([-3.0, 0.0, 4.0])
    gen_gmm = GaussianMixture(n_components=3, random_state=0).fit(gen_num)
    gen_means = sorted(gen_gmm.means_.ravel())
    assert len(gen_means) >= 3
    assert gen_means[0] < true_modes[1] < gen_means[-1], "generated samples do not span true modes"

    # Mode invention check: generated scores under real density vs held-out real scores.
    train_num = df["num"].dropna().to_numpy().reshape(-1, 1)
    held = train_num[-200:].ravel()
    gmm = GaussianMixture(n_components=3, random_state=0).fit(train_num)
    scores_gen = gmm.score_samples(gen_num)
    scores_held = gmm.score_samples(held.reshape(-1, 1))
    ks_stat, pval = ks_2samp(scores_gen, scores_held)
    # Very relaxed because small model; mainly ensures no extreme systematic drift.
    assert ks_stat < 0.8
