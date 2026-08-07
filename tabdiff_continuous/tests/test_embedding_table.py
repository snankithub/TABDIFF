import math
import pytest
import torch

from tabdiff_continuous.data.registry import ColumnRegistry, ColumnSpec, ColumnType
from tabdiff_continuous.model.denoiser import Denoiser
from tabdiff_continuous.model.embedding_table import NominalEmbedding


def _min_pairwise_distance(E):
    with torch.no_grad():
        dist = torch.cdist(E.detach(), E.detach())
        eye = torch.eye(dist.size(0), dtype=torch.bool)
        dist = dist.masked_fill(eye, float("inf"))
        return float(dist.min())


def test_phase_0_gate_fails_when_undertrained():
    registry = ColumnRegistry({
        "nom": ColumnSpec("nom", ColumnType.NOMINAL, cardinality=5, embedding_dim=8),
    })
    model = Denoiser(registry, embed_dim=16, hidden_dim=32)
    indices = torch.randint(0, 5, (100,))
    # Force E_live to be near-collapsed so gate fails even before training.
    with torch.no_grad():
        model.nominal_tables["nom"].E_live.copy_(torch.randn(5, 8) * 0.01)
    with pytest.raises(RuntimeError):
        from tabdiff_continuous.train import phase_0_embedding_warm_start
        phase_0_embedding_warm_start(
            model,
            registry,
            {"nom": indices},
            warm_start_steps=0,
            min_separation=1.0,
        )


def test_phase_0_gate_passes_when_trained():
    registry = ColumnRegistry({
        "nom": ColumnSpec("nom", ColumnType.NOMINAL, cardinality=5, embedding_dim=8),
    })
    model = Denoiser(registry, embed_dim=16, hidden_dim=32)
    indices = torch.randint(0, 5, (500,))
    from tabdiff_continuous.train import phase_0_embedding_warm_start
    phase_0_embedding_warm_start(
        model,
        registry,
        {"nom": indices},
        warm_start_steps=200,
        min_separation=0.2,
        lr=1e-2,
        batch_size=64,
    )
    assert _min_pairwise_distance(model.nominal_tables["nom"].E_live) > 0.2


def test_target_ema_converges_and_not_in_parameters():
    emb = NominalEmbedding(5, 8, ema_decay=0.9)
    emb.E_live.data += torch.randn_like(emb.E_live.data) * 0.5
    target0 = emb.E_target.clone()
    for _ in range(50):
        emb.update_target()
    diff0 = (target0 - emb.E_live).abs().mean()
    diff1 = (emb.E_target - emb.E_live).abs().mean()
    assert diff1 < diff0
    params = list(emb.parameters())
    assert all(p is not emb.E_target for p in params)


def test_skipped_column_target_gap_grows():
    registry = ColumnRegistry({
        "a": ColumnSpec("a", ColumnType.NOMINAL, cardinality=5, embedding_dim=8),
        "b": ColumnSpec("b", ColumnType.NOMINAL, cardinality=5, embedding_dim=8),
    })
    model = Denoiser(registry, embed_dim=16, hidden_dim=32, ema_decay=0.5)
    # Initialize target to live so both start equal.
    with torch.no_grad():
        for col in ["a", "b"]:
            model.nominal_tables[col].E_target.copy_(model.nominal_tables[col].E_live)
    # Make live tables diverge from target.
    with torch.no_grad():
        for col in ["a", "b"]:
            model.nominal_tables[col].E_live.data += torch.randn_like(model.nominal_tables[col].E_live.data) * 2.0
    for step in range(10):
        model.nominal_tables["a"].update_target()
        if step != 5:
            model.nominal_tables["b"].update_target()
    gap_a = (model.nominal_tables["a"].E_target - model.nominal_tables["a"].E_live).detach().abs().mean()
    gap_b = (model.nominal_tables["b"].E_target - model.nominal_tables["b"].E_live).detach().abs().mean()
    assert gap_b > gap_a
