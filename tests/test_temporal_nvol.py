"""Unit and synthetic end-to-end tests for Direction 1 (Temporal-Hierarchical NVOL + Flow Matching + Dual-Stream LLM)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.dual_caption import (  # noqa: E402
    apply_stream_dropout,
    inject_capdec_noise,
    score_captions_clip_from_embeddings,
)
from b2l.losses import (  # noqa: E402
    csls_similarity,
    hubness_gini,
    retrieval_metrics_from_sim,
    soft_contrastive_loss,
)
from b2l.models import (  # noqa: E402
    ConditionalFlowPrior,
    DualStreamAdapter,
    EEGAligner,
    SoftTemporalGate,
    VisualNVOLBridge,
    adapter_from_checkpoint,
)


def test_adaptive_pool_windows_share_param_count_and_dim():
    m_early = EEGAligner(n_channels=63, n_times=43, emb_size=40, proj_dim=1024, adaptive_pool_len=16, learnable_temp=True)
    m_late = EEGAligner(n_channels=63, n_times=90, emb_size=40, proj_dim=1024, adaptive_pool_len=16, learnable_temp=True)
    m_full = EEGAligner(n_channels=63, n_times=150, emb_size=40, proj_dim=1024, adaptive_pool_len=16, learnable_temp=True)
    assert m_early.encoder.out_dim == m_late.encoder.out_dim == m_full.encoder.out_dim == 640
    for m, t in ((m_early, 43), (m_late, 90), (m_full, 150)):
        z = m.embed(torch.randn(4, 1, 63, t))
        assert z.shape == (4, 1024)
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(4))
        t_val = m.temperature()
        assert 0.01 <= float(t_val.detach().item()) <= 1.0


def test_soft_contrastive_csls_and_hubness():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(16, 64), dim=-1)
    l_aligned = float(soft_contrastive_loss(z, z, temperature=0.07, beta=0.3, rel_weight=0.1))
    l_shifted = float(soft_contrastive_loss(z, z.roll(1, 0), temperature=0.07, beta=0.3, rel_weight=0.1))
    assert l_aligned < l_shifted

    # Construct synthetic hubness: column 0 gets a strong bias exceeding unit diagonal so most queries pick it first
    sim = z @ z.t()
    sim_hub = sim.clone()
    sim_hub[:, 0] += 1.2
    g_raw = hubness_gini(sim_hub, k=1)
    sim_csls = csls_similarity(sim_hub, k=5)
    g_csls = hubness_gini(sim_csls, k=1)
    assert g_raw > 0.5 and g_csls < g_raw
    assert retrieval_metrics_from_sim(sim_csls)["top1"] > retrieval_metrics_from_sim(sim_hub)["top1"]


def test_conditional_flow_prior_train_and_sample():
    torch.manual_seed(1)
    flow = ConditionalFlowPrior(target_dim=32, cond_dim=24, hidden_dim=64, depth=2, dropout=0.0)
    v = torch.nn.functional.normalize(torch.randn(12, 32), dim=-1)
    c = torch.nn.functional.normalize(torch.randn(12, 24), dim=-1)
    loss, parts = flow.training_loss(v, c, cos_weight=1.0, geo_weight=0.5, ctr_weight=0.2)
    assert torch.isfinite(loss) and {"flow_mse", "flow_cos_loss", "flow_geo_loss", "flow_ctr_loss"} == set(parts)
    loss.backward()

    v_hat, unc = flow.sample(c, n_steps=4, n_samples=3, method="heun", seed=42)
    assert v_hat.shape == (12, 32) and unc.shape == (12,)
    torch.testing.assert_close(v_hat.norm(dim=-1), torch.ones(12), atol=1e-5, rtol=1e-5)
    assert (unc >= 0.0).all()


def test_flow_prior_scale_and_time_embedding_fix():
    """Verify both Step-1 bugfixes: (1) sinusoidal time embedding varies across t in [0,1];
    (2) sqrt(D) variance-matched Flow Matching cleanly recovers a 128-d target manifold with low uncertainty."""
    from b2l.models.flow_prior import SinusoidalTimeEmbedding

    te = SinusoidalTimeEmbedding(64)
    e = torch.nn.functional.normalize(te(torch.tensor([0.0, 0.5, 1.0])), dim=-1)
    assert float((e[0] * e[2]).sum()) < 0.7, "time embedding should vary clearly across t in [0, 1]"

    torch.manual_seed(0)
    d = 128
    c = torch.nn.functional.normalize(torch.randn(32, d), dim=-1)
    # Orthogonal linear map on a high-dim unit sphere (simulates shifted modality geometry)
    q, _ = torch.linalg.qr(torch.randn(d, d))
    mu = torch.nn.functional.normalize(torch.randn(1, d), dim=-1)
    v = torch.nn.functional.normalize(0.7 * mu + 0.7 * (c @ q), dim=-1)

    flow = ConditionalFlowPrior(target_dim=d, cond_dim=d, hidden_dim=256, depth=2, dropout=0.0)
    opt = torch.optim.AdamW(flow.parameters(), lr=3e-3)
    for _ in range(120):
        loss, _ = flow.training_loss(v, c, cos_weight=1.0, geo_weight=0.5, ctr_weight=0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    v_hat, unc = flow.sample(c, n_steps=12, n_samples=4, method="heun", seed=0)
    mean_cos = float((v_hat * v).sum(dim=-1).mean())
    top1 = float(((v_hat @ v.t()).argmax(dim=1) == torch.arange(32)).float().mean())
    assert mean_cos > 0.90, f"expected high cosine after scale fix, got {mean_cos:.3f}"
    assert top1 > 0.90, f"expected high retrieval fidelity after scale fix, got {top1:.3f}"
    assert float(unc.mean()) < 0.25, f"expected low multi-sample dispersion, got {float(unc.mean()):.3f}"


def test_dual_stream_adapter_and_capdec_noise():
    torch.manual_seed(2)
    ad = DualStreamAdapter(mid_dim=32, high_dim=24, out_dim=16, n_mid_tokens=4, n_high_tokens=4)
    zm = torch.nn.functional.normalize(torch.randn(6, 32), dim=-1)
    zh = torch.nn.functional.normalize(torch.randn(6, 24), dim=-1)
    s1, s2 = ad.match_norm(zm, zh, target_norm=1.5)
    assert s1 > 0 and s2 > 0
    out = ad(zm, zh)
    assert out.shape == (6, 8, 16)
    ck = {
        "kind": "dual_stream",
        "adapter": ad.state_dict(),
        "mid_dim": 32,
        "high_dim": 24,
        "out_dim": 16,
        "n_mid_tokens": 4,
        "n_high_tokens": 4,
    }
    ad2 = adapter_from_checkpoint(ck)
    torch.testing.assert_close(ad2(zm, zh), out)

    zn = inject_capdec_noise(zm, 0.2, 0.4, prob=1.0)
    torch.testing.assert_close(zn.norm(dim=-1), torch.ones(6), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(zn, zm)


def test_synthetic_end_to_end_gates_1_to_4(tmp_path):
    """Full CPU end-to-end smoke test of Gate 1 -> Gate 2 -> Gate 3 -> Gate 4 on synthetic data."""
    sys.path.insert(0, str(REPO / "scripts"))
    from smoke_test import make_fake_tree, make_tiny_llm

    make_fake_tree(tmp_path, seed=7)
    env = {**os.environ, "B2L_ROOT": str(tmp_path)}
    py = sys.executable
    exp = [
        "expected.n_train=40",
        "expected.n_test=4",
        "expected.n_train_concepts=4",
        "expected.n_test_concepts=4",
        "paths.checksums=/nonexistent.json",
    ]
    split_file = tmp_path / "splits/concept_smoke.json"
    s2 = exp + ["split.n_val=10", "split.mode=concept", f"split.split_file={split_file}"]

    subprocess.run([py, "scripts/stage1_build_manifest.py", "--no-repo-copy", "--set", *exp], cwd=REPO, env=env, check=True)
    subprocess.run([py, "scripts/stage2_prepare_eeg.py", "--set", *s2], cwd=REPO, env=env, check=True)
    subprocess.run([py, "scripts/stage3_make_captions.py", "--template", "--set", *exp, "captions.name=smoke"], cwd=REPO, env=env, check=True)

    # Create synthetic multi-layer CLIP features in manifest order
    feat_dir = tmp_path / "data/features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    man_tr = pd.read_csv(tmp_path / "data/processed/sub-01/manifest_train.csv")
    rels = man_tr["img_relpath"].tolist()
    for fname, dim in (("clip_vitl14_l8", 32), ("clip_vitl14_l12", 32), ("clip_vitl14", 24), ("clip_vitl14_text", 24)):
        np.save(feat_dir / f"{fname}_train.npy", rng.standard_normal((len(man_tr), dim)).astype(np.float32))
        (feat_dir / f"{fname}_train_files.txt").write_text("\n".join(rels) + "\n")

    # Gate 1 (reduced targets & 2 epochs for fast CPU test)
    g1_cfg = tmp_path / "g1.yaml"
    g1_cfg.write_text(
        f"_base_: {REPO / 'configs/exp_gate1_nvol.yaml'}\n"
        f"split:\n  n_val: 10\n  mode: concept\n  split_file: {split_file}\n"
        "gate1:\n  tag: smoke_nvol\n  n_boot: 50\n"
        "  targets:\n    l4: null\n    l8: clip_vitl14_l8\n    l10: null\n    l12: clip_vitl14_l12\n"
        "    l14: null\n    l18: null\n    final_768: clip_vitl14\n    clip_text: clip_vitl14_text\n"
        "  model:\n    emb_size: 8\n    adaptive_pool_len: 4\n"
        "  train:\n    epochs: 2\n    batch_size: 8\n    train_eval_size: 10\n    device: cpu\n"
        "    early_stop:\n      patience: 0\n      min_epochs: 1\n"
    )
    subprocess.run([py, "scripts/exp_gate1_nvol_matrix.py", "--config", str(g1_cfg)], cwd=REPO, env=env, check=True)
    g1_out = tmp_path / "results/exp_nvol/sub-01/smoke_nvol/gate1"
    assert (g1_out / "gate1_report.md").exists() and (g1_out / "matrix.csv").exists()
    g1_sum = json.loads((g1_out / "summary.json").read_text())
    assert len(g1_sum["cells"]) == 3 * 4

    # Gate 2
    g2_cfg = tmp_path / "g2.yaml"
    g2_cfg.write_text(
        f"_base_: {REPO / 'configs/exp_gate2_flow.yaml'}\n"
        f"split:\n  n_val: 10\n  mode: concept\n  split_file: {split_file}\n"
        "gate2:\n  tag: smoke_nvol\n  gate1_tag: smoke_nvol\n  mid_target: l12\n  high_target: final_768\n  final_target: final_768\n"
        "  map_head:\n    hidden: 32\n    batch_size: 8\n    epochs: 2\n"
        "  flow:\n    hidden_dim: 32\n    depth: 2\n    batch_size: 8\n    epochs: 3\n    eval_every: 3\n    sample_steps: 3\n    n_samples: 2\n    device: cpu\n"
    )
    subprocess.run([py, "scripts/exp_gate2_flow_bridge.py", "--config", str(g2_cfg)], cwd=REPO, env=env, check=True)
    g2_out = tmp_path / "results/exp_nvol/sub-01/smoke_nvol/gate2"
    assert (g2_out / "gate2_report.md").exists() and (g2_out / "bridge_metrics.csv").exists()

    # Gate 3 (with tiny GPT-2 LM)
    from b2l.caption_utils import INSTRUCTION

    caps = pd.read_csv(tmp_path / "data/captions/smoke_train.csv")["caption"].tolist()
    make_tiny_llm(tmp_path / "tiny_llm", caps + [INSTRUCTION])
    g3_cfg = tmp_path / "g3.yaml"
    g3_cfg.write_text(
        f"_base_: {REPO / 'configs/exp_gate3_dual_llm.yaml'}\n"
        f"split:\n  n_val: 10\n  mode: concept\n  split_file: {split_file}\n"
        "gate3:\n  tag: smoke_nvol\n  gate2_tag: smoke_nvol\n  captions_name: smoke\n  bridge_vector_key: flow_m2\n"
        "  n_mid_tokens: 2\n  n_high_tokens: 2\n  max_new_tokens: 6\n  n_boot: 50\n"
        f"  llm:\n    name: {tmp_path / 'tiny_llm'}\n    dtype: float32\n    device: cpu\n"
        "  train:\n    epochs: 2\n    batch_size: 8\n    eval_batch_size: 8\n    eval_every_steps: 2\n    warmup_steps: 1\n"
    )
    subprocess.run([py, "scripts/exp_gate3_dual_llm.py", "--config", str(g3_cfg)], cwd=REPO, env=env, check=True)
    g3_out = tmp_path / "results/exp_nvol/sub-01/smoke_nvol/gate3"
    assert (g3_out / "gate3_report.md").exists()
    gm = pd.read_csv(g3_out / "group_metrics.csv")
    expected_groups = {
        "G3-0_upper_image", "G3-1_single_final", "G3-2_single_mid",
        "G3-3_entangled_dual", "G3-4_disentangled_dual", "G3-5_swapped_control", "G3-6_shuffled_control",
    }
    assert expected_groups == set(gm["group"])

    # Gate 4 (causal token masking + synthetic probe json)
    val_conds = json.loads(split_file.read_text())["val_idx"]
    probe_json = tmp_path / "probe_val.json"
    probe_json.write_text(json.dumps({
        "samples": [{"cond_idx": int(val_conds[0]), "items": [
            {"id": 1, "type": "color", "correct": "a photo", "wrong": ["blue"], "guessable": False},
            {"id": 2, "type": "relation", "correct": "thing", "wrong": ["other"], "guessable": False},
        ]}]
    }))
    subprocess.run(
        [py, "scripts/exp_gate4_causal_probe.py", "--config", str(g3_cfg), "--probe-json", str(probe_json)],
        cwd=REPO, env=env, check=True,
    )
    g4_out = tmp_path / "results/exp_nvol/sub-01/smoke_nvol/gate4"
    assert (g4_out / "gate4_report.md").exists() and (g4_out / "causal_captions.csv").exists()


def test_soft_temporal_gate_and_aligner():
    """Verify SoftTemporalGate smooth prior init, bounds, gradient flow, and EEGAligner integration."""
    torch.manual_seed(3)
    gate_e = SoftTemporalGate(n_times=150, prior_slice=(12, 55), init_in=2.2, init_out=-0.8, floor=0.10, ramp=5)
    gate_l = SoftTemporalGate(n_times=150, prior_slice=(50, 140), init_in=2.2, init_out=-0.8, floor=0.10, ramp=5)
    we, wl = gate_e.weights().detach(), gate_l.weights().detach()
    assert we.shape == (150,) and (we >= 0.10).all() and (we <= 1.0).all()
    assert float(we[20:45].mean()) > float(we[80:130].mean()) + 0.3
    assert float(wl[80:130].mean()) > float(wl[15:40].mean()) + 0.3

    m = EEGAligner(
        n_channels=8,
        n_times=150,
        emb_size=8,
        proj_dim=32,
        adaptive_pool_len=8,
        learnable_temp=True,
        soft_gate={"prior_slice": [12, 55], "prior_weight": 0.15, "smooth_weight": 0.10},
    )
    x = torch.randn(4, 1, 8, 150)
    z = m.embed(x)
    assert z.shape == (4, 32)
    loss = z.pow(2).mean() + m.temporal_gate_reg()
    loss.backward()
    assert m.temporal_gate.logits.grad is not None and float(m.temporal_gate.logits.grad.abs().sum()) > 0.0


def test_visual_nvol_bridge_single_and_dual_denoising():
    """Verify VisualNVOLBridge upgrades clean & noisy intermediate NVOL vectors onto target unit sphere."""
    torch.manual_seed(4)
    d_in, d_out = 64, 48
    n_tr, n_va = 256, 64
    q1 = torch.linalg.qr(torch.randn(d_in, d_in))[0][:, :d_out]
    q2 = torch.linalg.qr(torch.randn(d_in, d_in))[0][:, :d_out]
    mu = torch.nn.functional.normalize(torch.randn(1, d_out), dim=-1)
    x1 = torch.nn.functional.normalize(torch.randn(n_tr + n_va, d_in), dim=-1)
    x2 = torch.nn.functional.normalize(0.7 * x1 + 0.7 * torch.nn.functional.normalize(torch.randn(n_tr + n_va, d_in), dim=-1), dim=-1)
    y = torch.nn.functional.normalize(0.65 * mu + 0.75 * torch.nn.functional.normalize(x1 @ q1 + 0.5 * (x2 @ q2), dim=-1), dim=-1)

    for streams_all in ([x1], [x1, x2]):
        tr_s = [s[:n_tr] for s in streams_all]
        va_s = [s[n_tr:] for s in streams_all]
        br = VisualNVOLBridge([d_in] * len(streams_all), out_dim=d_out, hidden_dim=128, depth=2, dropout=0.1)
        opt = torch.optim.AdamW(br.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(80):
            br.train()
            loss, parts = br.training_loss(tr_s, y[:n_tr], noise_prob=0.85, sigma_min=0.15, sigma_max=0.95)
            assert torch.isfinite(loss) and {"bridge_cos_loss", "bridge_geo_loss", "bridge_ctr_loss"} == set(parts)
            opt.zero_grad()
            loss.backward()
            opt.step()
        br.eval()
        with torch.no_grad():
            va_noisy = [torch.nn.functional.normalize(s + 0.65 * torch.nn.functional.normalize(torch.randn_like(s), dim=-1), dim=-1) for s in va_s]
            y_hat = br(va_noisy)
        torch.testing.assert_close(y_hat.norm(dim=-1), torch.ones(n_va), atol=1e-5, rtol=1e-5)
        mean_cos = float((y_hat * y[n_tr:]).sum(dim=-1).mean())
        top5 = float(((y_hat @ y[n_tr:].t() > (y_hat * y[n_tr:]).sum(dim=-1, keepdim=True)).sum(dim=1) < 5).float().mean())
        assert mean_cos > 0.75, f"expected strong noisy cosine from VisualNVOLBridge, got {mean_cos:.3f}"
        assert top5 > 0.70, f"expected strong noisy Top-5 from VisualNVOLBridge, got {top5:.3f}"


def test_synthetic_end_to_end_step2_soft_and_two_stage(tmp_path):
    """End-to-end CPU test for Step 2 (Soft Temporal Gating + Two-Stage VisualNVOLBridge) across Gates 1-4."""
    sys.path.insert(0, str(REPO / "scripts"))
    from smoke_test import make_fake_tree, make_tiny_llm

    make_fake_tree(tmp_path, seed=13)
    env = {**os.environ, "B2L_ROOT": str(tmp_path)}
    py = sys.executable
    exp = [
        "expected.n_train=40",
        "expected.n_test=4",
        "expected.n_train_concepts=4",
        "expected.n_test_concepts=4",
        "paths.checksums=/nonexistent.json",
    ]
    split_file = tmp_path / "splits/concept_step2.json"
    s2 = exp + ["split.n_val=10", "split.mode=concept", f"split.split_file={split_file}"]

    subprocess.run([py, "scripts/stage1_build_manifest.py", "--no-repo-copy", "--set", *exp], cwd=REPO, env=env, check=True)
    subprocess.run([py, "scripts/stage2_prepare_eeg.py", "--set", *s2], cwd=REPO, env=env, check=True)
    subprocess.run([py, "scripts/stage3_make_captions.py", "--template", "--set", *exp, "captions.name=smoke"], cwd=REPO, env=env, check=True)

    feat_dir = tmp_path / "data/features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    man_tr = pd.read_csv(tmp_path / "data/processed/sub-01/manifest_train.csv")
    rels = man_tr["img_relpath"].tolist()
    for fname, dim in (("clip_vitl14_l10", 32), ("clip_vitl14_l14", 32), ("clip_vitl14", 24)):
        np.save(feat_dir / f"{fname}_train.npy", rng.standard_normal((len(man_tr), dim)).astype(np.float32))
        (feat_dir / f"{fname}_train_files.txt").write_text("\n".join(rels) + "\n")

    # Gate 1 with Soft Temporal Gating
    g1_cfg = tmp_path / "g1_v2.yaml"
    g1_cfg.write_text(
        f"_base_: {REPO / 'configs/exp_gate1_nvol_v2.yaml'}\n"
        f"split:\n  n_val: 10\n  mode: concept\n  split_file: {split_file}\n"
        "gate1:\n  tag: smoke_v2\n  n_boot: 50\n"
        "  model:\n    emb_size: 8\n    adaptive_pool_len: 4\n"
        "  train:\n    epochs: 2\n    batch_size: 8\n    train_eval_size: 10\n    device: cpu\n"
        "    early_stop:\n      patience: 0\n      min_epochs: 1\n"
    )
    subprocess.run([py, "scripts/exp_gate1_nvol_matrix.py", "--config", str(g1_cfg)], cwd=REPO, env=env, check=True)
    g1_out = tmp_path / "results/exp_nvol/sub-01/smoke_v2/gate1"
    g1_sum = json.loads((g1_out / "summary.json").read_text())
    assert len(g1_sum["cells"]) == 3 * 3
    assert "Gate (E / L)" in (g1_out / "gate1_report.md").read_text()
    early_pred = np.load(g1_out / "early__l10/val_predictions.npz")
    assert "gate_weights" in early_pred and early_pred["gate_weights"].shape == (150,)

    # Gate 2 with Two-Stage VisualNVOLBridge
    g2_cfg = tmp_path / "g2_v2.yaml"
    g2_cfg.write_text(
        f"_base_: {REPO / 'configs/exp_gate2_flow_v2.yaml'}\n"
        f"split:\n  n_val: 10\n  mode: concept\n  split_file: {split_file}\n"
        "gate2:\n  tag: smoke_v2\n  gate1_tag: smoke_v2\n"
        "  map_head:\n    hidden: 32\n    batch_size: 8\n    epochs: 2\n"
        "  flow:\n    hidden_dim: 32\n    depth: 2\n    batch_size: 8\n    epochs: 3\n    eval_every: 3\n    sample_steps: 3\n    n_samples: 2\n    device: cpu\n"
        "  nvol_bridge:\n    enabled: true\n    hidden_dim: 32\n    depth: 1\n    batch_size: 8\n    epochs: 3\n"
    )
    subprocess.run([py, "scripts/exp_gate2_flow_bridge.py", "--config", str(g2_cfg)], cwd=REPO, env=env, check=True)
    g2_out = tmp_path / "results/exp_nvol/sub-01/smoke_v2/gate2"
    g2_sum = json.loads((g2_out / "summary.json").read_text())
    assert g2_sum["use_two_stage_nvol_bridge"] is True
    assert {"early_to_mid", "late_to_high", "full_to_high", "full_to_final", "full_to_final_nvol_dual"} <= set(g2_sum["pairs"])

    # Gate 3 + Gate 4
    from b2l.caption_utils import INSTRUCTION

    caps = pd.read_csv(tmp_path / "data/captions/smoke_train.csv")["caption"].tolist()
    make_tiny_llm(tmp_path / "tiny_llm", caps + [INSTRUCTION])
    g3_cfg = tmp_path / "g3_v2.yaml"
    g3_cfg.write_text(
        f"_base_: {REPO / 'configs/exp_gate3_dual_llm_v2.yaml'}\n"
        f"split:\n  n_val: 10\n  mode: concept\n  split_file: {split_file}\n"
        "gate3:\n  tag: smoke_v2\n  gate2_tag: smoke_v2\n  captions_name: smoke\n  bridge_vector_key: flow_m2\n"
        "  n_mid_tokens: 2\n  n_high_tokens: 2\n  max_new_tokens: 6\n  n_boot: 50\n"
        f"  llm:\n    name: {tmp_path / 'tiny_llm'}\n    dtype: float32\n    device: cpu\n"
        "  train:\n    epochs: 2\n    batch_size: 8\n    eval_batch_size: 8\n    eval_every_steps: 2\n    warmup_steps: 1\n"
    )
    subprocess.run([py, "scripts/exp_gate3_dual_llm.py", "--config", str(g3_cfg)], cwd=REPO, env=env, check=True)
    gm = pd.read_csv(tmp_path / "results/exp_nvol/sub-01/smoke_v2/gate3/group_metrics.csv")
    assert {
        "G3-0_upper_image", "G3-1_single_final", "G3-1_final_via_nvol", "G3-1_final_via_nvol_dual",
        "G3-1_final_nvol_map_rescaled", "G3-2_single_mid", "G3-3_entangled_dual", "G3-4_disentangled_dual",
        "G3-5_swapped_control", "G3-6_shuffled_control", "G3-4_map_rescaled", "G3-2_mid_map_rescaled",
    } == set(gm["group"])
    subprocess.run([py, "scripts/exp_gate4_causal_probe.py", "--config", str(g3_cfg)], cwd=REPO, env=env, check=True)
    assert (tmp_path / "results/exp_nvol/sub-01/smoke_v2/gate4/gate4_report.md").exists()

    # Step 3 (Method 4): Gate 3 + Gate 4 reusing smoke_v2 Gate 2 outputs with Stream Dropout + calibrated asymmetric noise
    g3_v3_cfg = tmp_path / "g3_v3.yaml"
    g3_v3_cfg.write_text(
        f"_base_: {REPO / 'configs/exp_gate3_dual_llm_v3.yaml'}\n"
        f"split:\n  n_val: 10\n  mode: concept\n  split_file: {split_file}\n"
        "gate3:\n  tag: smoke_v3\n  gate2_tag: smoke_v2\n  captions_name: smoke\n  bridge_vector_key: flow_m2\n"
        "  n_mid_tokens: 2\n  n_high_tokens: 2\n  max_new_tokens: 6\n  n_boot: 50\n"
        f"  llm:\n    name: {tmp_path / 'tiny_llm'}\n    dtype: float32\n    device: cpu\n"
        "  train:\n    epochs: 2\n    batch_size: 8\n    eval_batch_size: 8\n    eval_every_steps: 2\n    warmup_steps: 1\n"
        "  clip_eval:\n    enabled: false\n"
    )
    subprocess.run([py, "scripts/exp_gate3_dual_llm.py", "--config", str(g3_v3_cfg)], cwd=REPO, env=env, check=True)
    gm3 = pd.read_csv(tmp_path / "results/exp_nvol/sub-01/smoke_v3/gate3/group_metrics.csv")
    assert {"G3-4_disentangled_dual", "G3-4_map_rescaled", "G3-4_recentered", "G3-1_final_nvol_recentered"} <= set(gm3["group"])
    assert "Stream Dropout:" in (tmp_path / "results/exp_nvol/sub-01/smoke_v3/gate3/gate3_report.md").read_text()
    subprocess.run([py, "scripts/exp_gate4_causal_probe.py", "--config", str(g3_v3_cfg)], cwd=REPO, env=env, check=True)
    assert (tmp_path / "results/exp_nvol/sub-01/smoke_v3/gate4/gate4_report.md").exists()


def test_stream_dropout_and_clip_caption_scoring():
    """Verify mutually-exclusive Stream Dropout and CLIPScore / Cap2Img retrieval metrics."""
    torch.manual_seed(5)
    b, dm, dh = 2000, 16, 12
    zm = torch.nn.functional.normalize(torch.randn(b, dm), dim=-1)
    zh = torch.nn.functional.normalize(torch.randn(b, dh), dim=-1)
    mum = torch.nn.functional.normalize(torch.ones(1, dm), dim=-1)
    muh = torch.nn.functional.normalize(torch.ones(1, dh), dim=-1)

    gen = torch.Generator().manual_seed(11)
    om, oh = apply_stream_dropout(zm, zh, mum, muh, drop_mid_prob=0.15, drop_high_prob=0.25, mode="mean", generator=gen)
    is_m_dropped = torch.isclose(om, mum.expand_as(om), atol=1e-5).all(dim=-1)
    is_h_dropped = torch.isclose(oh, muh.expand_as(oh), atol=1e-5).all(dim=-1)
    # Never drop both streams on the same sample
    assert not (is_m_dropped & is_h_dropped).any()
    assert 0.11 < float(is_m_dropped.float().mean()) < 0.19
    assert 0.21 < float(is_h_dropped.float().mean()) < 0.29

    # CLIPScore + Cap2Img Retrieval scoring
    v = torch.nn.functional.normalize(torch.randn(40, 32), dim=-1)
    t_good = torch.nn.functional.normalize(v + 0.2 * torch.nn.functional.normalize(torch.randn_like(v), dim=-1), dim=-1)
    t_shuf = t_good[torch.roll(torch.arange(40), 1)]
    s_good, p_good = score_captions_clip_from_embeddings(t_good, v, csls_k=5)
    s_shuf, p_shuf = score_captions_clip_from_embeddings(t_shuf, v, csls_k=5)
    assert s_good["clip_cos"] > 0.85 and s_good["cap2img_top5"] == 1.0 and s_good["cap2img_csls_top5"] == 1.0
    assert s_shuf["clip_cos"] < 0.25 and s_shuf["cap2img_top5"] < 0.25
    assert p_good["clip_cos"].shape == (40,) and p_good["cap2img_top5_hit"].shape == (40,)
