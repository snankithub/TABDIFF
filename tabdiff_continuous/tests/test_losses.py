import pytest
import torch

from tabdiff_continuous.model.embedding_table import NominalEmbedding
from tabdiff_continuous.losses import rounding_loss, repulsion_loss


def test_rounding_loss_gradient_flow():
    emb = NominalEmbedding(5, 8)
    x0_hat = torch.randn(10, 8, requires_grad=True)
    targets = torch.randint(0, 5, (10,))
    loss = rounding_loss(x0_hat, targets, emb.E_target)
    loss.backward()
    assert x0_hat.grad is not None
    assert x0_hat.grad.abs().sum() > 0


def test_repulsion_loss_decreases_violations():
    emb = NominalEmbedding(5, 4)
    # Deliberately collapse embeddings.
    emb.E_live.data = torch.randn(5, 4) * 0.01
    opt = torch.optim.SGD([emb.E_live], lr=0.1)
    initial = repulsion_loss(emb.E_live, margin=1.0).item()
    for _ in range(100):
        loss = repulsion_loss(emb.E_live, margin=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    final = repulsion_loss(emb.E_live, margin=1.0).item()
    assert final < initial
    dist = torch.cdist(emb.E_live, emb.E_live)
    eye = torch.eye(5, dtype=torch.bool)
    min_dist = dist.masked_fill(eye, float("inf")).min()
    assert min_dist > 0.1
