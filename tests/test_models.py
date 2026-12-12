import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.losses import paired_mse_loss, symmetric_contrastive_loss, topk_retrieval  # noqa: E402
from b2l.models import EEGAligner  # noqa: E402


def test_shapes_match_report():
    m = EEGAligner()
    assert m.encoder.out_dim == 1440
    x = torch.randn(3, 1, 63, 250)
    assert m.encoder(x).shape == (3, 1440)
    z = m.embed(x)
    assert z.shape == (3, 768)
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(3))


def test_losses_and_retrieval():
    z = torch.nn.functional.normalize(torch.randn(8, 768), dim=-1)
    assert float(paired_mse_loss(z, z)) == pytest.approx(0.0, abs=1e-7)
    assert float(symmetric_contrastive_loss(z, z, 0.07)) < float(symmetric_contrastive_loss(z, z.roll(1, 0), 0.07))
    assert topk_retrieval(z, z)["top1"] == 1.0


def test_retrieval_metrics_and_embedding_stats():
    from b2l.losses import embedding_stats, retrieval_metrics, retrieval_ranks

    z = torch.nn.functional.normalize(torch.randn(20, 64), dim=-1)
    m = retrieval_metrics(z, z)
    assert m["top1"] == 1.0 and m["mrr"] == pytest.approx(1.0) and m["median_rank"] == 1.0
    rank, sim = retrieval_ranks(z, z.roll(1, 0))            # true image is never the most similar one
    assert sim.shape == (20, 20) and int(rank.min()) >= 2
    same = z[:1].repeat(20, 1)                              # collapsed predictions
    s = embedding_stats(same)
    assert s["emb_mean_norm"] == pytest.approx(1.0, abs=1e-5) and s["pair_cos"] == pytest.approx(1.0, abs=1e-4)
    assert embedding_stats(z)["emb_mean_norm"] < 0.6
