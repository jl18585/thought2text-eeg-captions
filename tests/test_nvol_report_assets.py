"""Unit tests for Gate 4 extended analysis, NVOL test evaluation helpers, and single-sample trace instrumentation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest
import torch

from b2l.export_trace import (
    _instrument_flow_ode,
    _instrument_gate1_encoder,
    _select_qualitative_test_samples,
)
from b2l.gate4_analysis import analyze_gate4_captions, paired_bootstrap_ci
from b2l.models import ConditionalFlowPrior, EEGAligner, MapHead, VisualNVOLBridge
from b2l.nvol_test_eval import (
    load_gate1_encoder,
    load_gate2_pair_bridge,
    load_visual_nvol_bridge,
    prepare_test_eeg_for_cell,
)


def test_paired_bootstrap_ci_detects_clear_shift():
    a = np.array([1.0, 1.2, 0.9, 1.1, 1.3, 1.0, 1.1, 0.95])
    b = np.array([0.2, 0.3, 0.1, 0.25, 0.3, 0.2, 0.25, 0.15])
    res = paired_bootstrap_ci(a, b, n_boot=1000, seed=2023)
    assert res["mean"] > 0.7
    assert res["ci95"][0] > 0.6
    assert res["p_two_sided"] < 0.01


def test_analyze_gate4_captions_lexical_and_uncertainty(tmp_path):
    csv_path = tmp_path / "causal_captions.csv"
    df = pd.DataFrame({
        "cond_idx": [0, 1, 2, 3],
        "concept": ["truck", "apple", "bench", "cat"],
        "reference": [
            "A red truck parked on the road.",
            "A green apple sits on a wooden table.",
            "A brown wooden bench in a park.",
            "A white cat sleeping on a bed.",
        ],
        "gen_full": [
            "A red truck parked on the road.",
            "A green apple on a table.",
            "A wooden bench in the grass.",
            "A white cat on a bed.",
        ],
        "gen_mask_early_mid": [
            "A truck parked on the road.",
            "An apple on a table.",
            "A bench in the grass.",
            "A cat on a bed.",
        ],
        "gen_mask_late_high": [
            "A red box on a surface.",
            "A green bowl on a surface.",
            "A brown cup on a surface.",
            "A white plate on a surface.",
        ],
        "nll_full": [1.5, 1.6, 1.4, 1.5],
        "nll_mask_early_mid": [1.9, 2.0, 1.8, 1.9],
        "nll_mask_late_high": [3.5, 3.6, 3.4, 3.5],
    })
    df.to_csv(csv_path, index=False)
    out = analyze_gate4_captions(csv_path, tmp_path / "out", tag="unit_test", n_boot=500, seed=2023)
    assert (tmp_path / "out" / "gate4_extended_report.md").exists()
    assert (tmp_path / "out" / "paired_stats.json").exists()
    assert (tmp_path / "out" / "per_sample_metrics.csv").exists()
    assert out["extended_stats"]["full"]["object_named"] == 4
    assert out["extended_stats"]["mask_late_high"]["object_named"] == 0
    # Masking early_mid drops visual attributes more than masking late_high, while late_high drops objects
    assert out["paired_bootstrap"]["full_minus_mask_early_mid"]["visual_attr_f1"]["mean"] > 0.3
    assert out["paired_bootstrap"]["full_minus_mask_late_high"]["object_hit"]["mean"] == pytest.approx(1.0)


def test_checkpoint_roundtrip_and_instrumentation(tmp_path):
    # Gate 1 roundtrip + instrumentation
    mcfg = {
        "n_channels": 8,
        "n_times": 60,
        "emb_size": 16,
        "dropout": 0.1,
        "proj_dim": 32,
        "drop_proj": 0.1,
        "adaptive_pool_len": 8,
        "learnable_temp": True,
        "soft_gate": {"prior_slice": [5, 25], "floor": 0.1, "ramp": 3},
    }
    m = EEGAligner.from_config(mcfg)
    ck1 = {
        "model": m.state_dict(),
        "model_config": mcfg,
        "time_slice": [0, 60],
        "norm_stats": {"mean": np.zeros(8, dtype=np.float32), "std": np.ones(8, dtype=np.float32)},
    }
    p1 = tmp_path / "g1_best.pt"
    torch.save(ck1, p1)
    m_loaded, ck_loaded = load_gate1_encoder(p1, torch.device("cpu"))
    x_raw = np.random.randn(2, 1, 8, 80).astype(np.float32)
    x_prep = prepare_test_eeg_for_cell(x_raw, ck_loaded, torch.device("cpu"))
    assert tuple(x_prep.shape) == (2, 1, 8, 60)
    inst = _instrument_gate1_encoder(m_loaded, x_prep[:1])
    assert inst["shapes"]["unit_embed"] == [1, 32]
    assert inst["soft_gate_weights"].shape == (60,)
    assert inst["z_unit"].shape == (32,)

    # Gate 2 ConditionalFlowPrior + MapHead roundtrip + ODE instrumentation
    flow = ConditionalFlowPrior(target_dim=32, cond_dim=32, hidden_dim=64, depth=2, dropout=0.0)
    mh = MapHead(32, 32, hidden=48, dropout=0.0)
    mu = torch.randn(1, 32)
    p2 = tmp_path / "bridge_best.pt"
    torch.save(
        {
            "flow": flow.state_dict(),
            "flow_config": flow.config_dict(),
            "map_head": mh.state_dict(),
            "pic_mean": mu,
            "pic_radius": 0.7,
        },
        p2,
    )
    f_l, mh_l, mu_l, rad_l, _ = load_gate2_pair_bridge(p2, torch.device("cpu"))
    assert rad_l == pytest.approx(0.7)
    ode = _instrument_flow_ode(f_l, torch.randn(1, 32), torch.randn(1, 32), mu_l, n_steps=4, n_samples=3, seed=2023)
    assert ode["v_hat"].shape == (1, 32)
    assert ode["ode_cos_to_true"].shape == (3, 5)
    assert ode["ode_t"].shape == (5,)

    # VisualNVOLBridge roundtrip
    br = VisualNVOLBridge(in_dims=[32, 32], out_dim=24, hidden_dim=48, depth=1, dropout=0.0)
    p3 = tmp_path / "visual_bridge_best.pt"
    torch.save({"bridge": br.state_dict(), "bridge_config": br.config_dict()}, p3)
    br_l, _ = load_visual_nvol_bridge(p3, torch.device("cpu"))
    out_v = br_l([torch.randn(2, 32), torch.randn(2, 32)])
    assert tuple(out_v.shape) == (2, 24)


def test_select_qualitative_test_samples():
    rows = []
    for cid in range(10):
        rows.append({
            "system": "G3-4_disentangled_dual",
            "cond_idx": cid,
            "concept": f"obj_{cid}",
            "adequacy": 4.0 if cid < 2 else (2.0 if cid < 5 else 1.0),
            "clipscore": 0.6 if cid < 2 else (0.35 if cid < 5 else 0.1),
            "object_hit": 1 if cid < 2 else 0,
        })
        rows.append({
            "system": "G3-0_upper_image",
            "cond_idx": cid,
            "concept": f"obj_{cid}",
            "adequacy": 4.0,
            "clipscore": 0.65,
            "object_hit": 1,
        })
    picked = _select_qualitative_test_samples(pd.DataFrame(rows), n_per_bucket=2)
    assert len(picked) == 6
    assert [p["category"] for p in picked].count("success") == 2
    assert [p["category"] for p in picked].count("partial") == 2
    assert [p["category"] for p in picked].count("failure") == 2


class _TinyToyTok:
    eos_token = "<eos>"
    pad_token_id = 0
    unk_token_id = None
    chat_template = None

    def __init__(self):
        self.vocab = ["<pad>", "<eos>", "A", "red", "truck", "on", "road", "."]
        self._id = {t: i for i, t in enumerate(self.vocab)}

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, list):
            return {"input_ids": [[2, 3] for _ in text]}
        return {"input_ids": [2, 3]}

    def convert_tokens_to_ids(self, tok):
        return self._id.get(tok, 1)

    def convert_ids_to_tokens(self, ids):
        return [self.vocab[i % len(self.vocab)] for i in ids]

    def decode(self, ids, skip_special_tokens=True):
        toks = [self.vocab[i % len(self.vocab)] for i in ids if not (skip_special_tokens and i in (0, 1))]
        return " ".join(toks)


class _TinyToyLM(torch.nn.Module):
    def __init__(self, vocab_size=8, hidden=16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, hidden)
        self.head = torch.nn.Linear(hidden, vocab_size)
        # Force deterministic finite generation: emit token 2, 3, then eos (1)
        self._step = 0

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds, attention_mask=None, use_cache=False):
        b, seq, _ = inputs_embeds.shape
        logits = self.head(inputs_embeds)
        # Make last token cleanly terminate after a few tokens
        if seq >= 23:
            logits = logits.clone()
            logits[:, -1, 1] = 20.0
        return type("Out", (), {"logits": logits})()


def test_nvol_test_eval_report_handles_anchor_empty_nll_and_merges(tmp_path):
    """End-to-end test of run_nvol_test_eval(parts=['report']) with real empty-string anchor cells."""
    from b2l.nvol_test_eval import run_nvol_test_eval
    from b2l.utils import save_json

    subject, tag = "sub-01", "nvol_v3_test"
    proc = tmp_path / "data" / "processed" / subject
    proc.mkdir(parents=True)
    n = 6
    man = pd.DataFrame({
        "split": ["test"] * n,
        "cond_idx": list(range(n)),
        "partition": ["test_images"] * n,
        "concept_idx": list(range(1, n + 1)),
        "concept": [f"{i:05d}_obj{i}" for i in range(1, n + 1)],
        "concept_name": [f"obj{i}" for i in range(1, n + 1)],
        "img_name": [f"obj{i}.jpg" for i in range(1, n + 1)],
        "img_relpath": [f"test_images/{i:05d}_obj{i}/obj{i}.jpg" for i in range(1, n + 1)],
        "feature_row": list(range(n)),
        "eeg_reps": [80] * n,
    })
    man.to_csv(proc / "manifest_test.csv", index=False)

    out_dir = tmp_path / "results" / "exp_nvol" / subject / tag / "test_eval"
    out_dir.mkdir(parents=True)
    systems = [
        "G3-0_upper_image", "G3-1_single_final", "G3-4_disentangled_dual",
        "G3-4_recentered", "G3-6_shuffled_control", "anchor:reference_shuffled", "anchor:reference",
    ]
    base_rows, tm_rows, cs_rows, j_rows = [], [], [], []
    for s in systems:
        is_anc = s.startswith("anchor:")
        for cid in range(n):
            base_rows.append({
                "system": s, "cond_idx": cid, "concept": f"obj{cid+1}",
                "reference": f"A red obj{cid+1} on a table.",
                "candidate_raw": f"A red obj{cid+1} on a table.",
                "candidate": f"A red obj{cid+1} on a table.",
                "nll_per_tok": float("nan") if is_anc else 2.5,
                "object_hit": 1 if s != "G3-6_shuffled_control" else 0,
                "unigram_f1": 0.5,
            })
            tm_rows.append({
                "system": s, "cond_idx": cid,
                "bleu1": 0.4, "bleu4": 0.1, "rouge1": 0.45, "rouge2": 0.15,
                "rougeL": 0.4, "meteor": 0.35, "bertscore_f1": 0.91,
            })
            cs_rows.append({
                "system": s, "cond_idx": cid,
                "clip_cos": 0.2, "clipscore": 0.5, "cap2img_top5_hit": 1.0, "cap2img_rr": 0.5,
            })
            j_rows.append({
                "system": s, "cond_idx": cid,
                "judge_raw": '{"fluency": 5, "adequacy": 3}', "fluency": 5.0, "adequacy": 3.0,
            })
    pd.DataFrame(base_rows).to_csv(out_dir / "base_captions.csv", index=False)
    pd.DataFrame(tm_rows).to_csv(out_dir / "text_metrics.csv", index=False)
    pd.DataFrame(cs_rows).to_csv(out_dir / "clipscore.csv", index=False)
    pd.DataFrame(j_rows).to_csv(out_dir / "judge.csv", index=False)
    save_json({
        "tag": tag, "gate2_tag": "g2", "gate1_tag": "g1", "subject": subject,
        "n_test": n, "captions_name": "qwen25vl7b_simple",
        "systems": [{"system": s, "description": s} for s in systems],
    }, out_dir / "generation_meta.json")
    save_json({"clipscore": {"cap2img_by_system": {s: {"cap2img_csls_top5": 0.5} for s in systems}}}, out_dir / "parts_info.json")

    cfg = {
        "subject": subject,
        "experiment": {"seed": 2023, "output_root": str(tmp_path)},
        "paths": {"processed_dir": str(proc)},
        "gate3": {"tag": tag, "gate2_tag": "g2", "llm": {"device": "cpu"}},
    }
    eval8_cfg = {"eval8": {"seed": 2023, "n_boot": 200}}
    rc = run_nvol_test_eval(cfg, eval8_cfg, parts=["report"])
    assert rc == 0
    assert (out_dir / "per_caption.csv").exists()
    assert (out_dir / "metrics_table.md").exists()
    assert (out_dir / "paired_stats.md").exists()
    assert (out_dir / "final_report.md").exists()
    assert (out_dir / "summary.json").exists()
    assert (tmp_path / "results" / "exp_nvol" / subject / "test_evaluations.jsonl").exists()


def test_export_report_assets_full_end_to_end(tmp_path, monkeypatch):
    """Full end-to-end synthetic run of export_report_assets covering qual_images + single-sample trace."""
    import types
    from PIL import Image
    from b2l.export_trace import export_report_assets
    from b2l.models import DualStreamAdapter
    from b2l.utils import save_json

    subject, g1_tag, g2_tag, g3_tag = "sub-01", "g1", "g2", "g3"
    n_tr, n_te, C, T_raw, T_sl = 8, 6, 8, 80, 60
    D_mid, D_hn, D_fin, H = 32, 32, 24, 16

    proc = tmp_path / "data" / "processed" / subject
    eeg_dir = tmp_path / "data" / "raw" / "eeg"
    img_root = tmp_path / "data" / "raw" / "images"
    feat_dir = tmp_path / "data" / "features"
    cap_dir = tmp_path / "data" / "captions"
    for d in (proc, eeg_dir, img_root, feat_dir, cap_dir):
        d.mkdir(parents=True)

    # Create manifests, images, captions, CLIP features
    def _make_part(part, n, part_dir):
        rows, rels, cap_rows = [], [], []
        for i in range(n):
            cname = f"obj{part[0]}{i}"
            rel = f"{part_dir}/{i+1:05d}_{cname}/{cname}_01s.jpg"
            p = img_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), color=(10 * i % 255, 100, 150)).save(p)
            rows.append({
                "split": part, "cond_idx": i, "partition": part_dir, "concept_idx": i + 1,
                "concept": f"{i+1:05d}_{cname}", "concept_name": cname,
                "img_name": f"{cname}_01s.jpg", "img_relpath": rel, "feature_row": i, "eeg_reps": 4,
            })
            rels.append(rel)
            cap_rows.append({"cond_idx": i, "img_relpath": rel, "concept": cname, "caption": f"A red {cname} on a table."})
        pd.DataFrame(rows).to_csv(proc / f"manifest_{part}.csv", index=False)
        pd.DataFrame(cap_rows).to_csv(cap_dir / f"simple_{part}.csv", index=False)
        for fname, dim in (("clip_l10", D_mid), ("clip_l14", D_hn), ("clip_fin", D_fin)):
            np.save(feat_dir / f"{fname}_{part}.npy", np.random.randn(n, dim).astype(np.float32))
            (feat_dir / f"{fname}_{part}_files.txt").write_text("\n".join(rels) + "\n")

    _make_part("train", n_tr, "training_images")
    _make_part("test", n_te, "test_images")

    # Raw and averaged test EEG + stage1_audit.json
    raw_te = np.random.randn(n_te, 10, C, T_raw).astype(np.float32)
    np.save(eeg_dir / "preprocessed_eeg_test.npy", {
        "preprocessed_eeg_data": raw_te,
        "ch_names": [f"Ch{i}" for i in range(C)],
        "times": (np.arange(T_raw + 10) / 250.0).astype(np.float32),
    })
    np.save(proc / "eeg_test_avg.npy", raw_te.mean(axis=1, keepdims=True))
    save_json({"info": {"eeg_test": {"ch_names": [f"Ch{i}" for i in range(C)]}}}, proc / "stage1_audit.json")

    # Gate 1 checkpoints + summary
    g1_root = tmp_path / "results" / "exp_nvol" / subject / g1_tag / "gate1"
    g1_ckpt = tmp_path / "checkpoints" / "exp_nvol" / subject / g1_tag / "gate1"
    g1_cells = []
    for win, tgt, dim, has_gate in (("early", "l10", D_mid, True), ("late", "l14", D_hn, True), ("full", "final_768", D_fin, False)):
        mcfg = {
            "n_channels": C, "n_times": T_sl, "emb_size": 8, "dropout": 0.1,
            "proj_dim": dim, "drop_proj": 0.1, "adaptive_pool_len": 6, "learnable_temp": True,
            "soft_gate": {"prior_slice": [5, 25], "floor": 0.1, "ramp": 3} if has_gate else None,
        }
        m = EEGAligner.from_config(mcfg)
        cdir = g1_ckpt / f"{win}__{tgt}"
        rdir = g1_root / f"{win}__{tgt}"
        cdir.mkdir(parents=True, exist_ok=True)
        rdir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": m.state_dict(), "model_config": mcfg, "time_slice": [0, T_sl],
            "norm_stats": {"mean": np.zeros(C, np.float32), "std": np.ones(C, np.float32)},
        }, cdir / "best.pt")
        np.savez_compressed(rdir / "val_predictions.npz", z_eeg_train=np.random.randn(n_tr, dim).astype(np.float32))
        g1_cells.append({
            "window": win, "target": tgt, "checkpoint_best": str(cdir / "best.pt"),
            "predictions_npz": str(rdir / "val_predictions.npz"),
        })
    save_json({
        "tag": g1_tag, "subject": subject,
        "targets": {"l10": "clip_l10", "l14": "clip_l14", "final_768": "clip_fin"},
        "cells": g1_cells,
    }, g1_root / "summary.json")

    # Gate 2 checkpoints + summary
    g2_root = tmp_path / "results" / "exp_nvol" / subject / g2_tag / "gate2"
    g2_ckpt = tmp_path / "checkpoints" / "exp_nvol" / subject / g2_tag / "gate2"
    g2_pairs = {}
    for pname, dim in (("early_to_mid", D_mid), ("late_to_high_nvol", D_hn)):
        fl = ConditionalFlowPrior(target_dim=dim, cond_dim=dim, hidden_dim=32, depth=1, dropout=0.0)
        mh = MapHead(dim, dim, hidden=32, dropout=0.0)
        pdir = g2_ckpt / pname
        pdir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "flow": fl.state_dict(), "flow_config": fl.config_dict(),
            "map_head": mh.state_dict(), "pic_mean": torch.zeros(1, dim), "pic_radius": 0.7,
        }, pdir / "bridge_best.pt")
        g2_pairs[pname] = {"checkpoint": str(pdir / "bridge_best.pt")}
    br = VisualNVOLBridge(in_dims=[D_hn], out_dim=D_fin, hidden_dim=32, depth=1, dropout=0.0)
    bdir = g2_ckpt / "nvol_bridge_single"
    bdir.mkdir(parents=True, exist_ok=True)
    torch.save({"bridge": br.state_dict(), "bridge_config": br.config_dict()}, bdir / "visual_bridge_best.pt")
    g2_root.mkdir(parents=True, exist_ok=True)
    save_json({
        "tag": g2_tag, "gate1_tag": g1_tag, "mid_target": "l10", "high_nvol_target": "l14",
        "high_target": "final_768", "use_two_stage_nvol_bridge": True,
        "pairs": g2_pairs, "nvol_bridge": {"single": {"checkpoint": str(bdir / "visual_bridge_best.pt")}},
    }, g2_root / "summary.json")

    # Gate 3 DualStreamAdapter checkpoint + summary + test_eval/per_caption.csv
    g3_root = tmp_path / "results" / "exp_nvol" / subject / g3_tag / "gate3"
    g3_ckpt = tmp_path / "checkpoints" / "exp_nvol" / subject / g3_tag / "gate3"
    te_root = tmp_path / "results" / "exp_nvol" / subject / g3_tag / "test_eval"
    for d in (g3_root, g3_ckpt, te_root):
        d.mkdir(parents=True, exist_ok=True)
    ad = DualStreamAdapter(D_mid, D_fin, H, n_mid_tokens=4, n_high_tokens=4)
    torch.save({
        "kind": "dual_stream", "mid_dim": D_mid, "high_dim": D_fin, "out_dim": H,
        "n_mid_tokens": 4, "n_high_tokens": 4, "adapter": ad.state_dict(),
    }, g3_ckpt / "adapter_dual_best.pt")
    save_json({"tag": g3_tag, "adapters": {"dual": {"checkpoint": str(g3_ckpt / "adapter_dual_best.pt")}}}, g3_root / "summary.json")

    per_rows = []
    for s in ("G3-0_upper_image", "G3-4_disentangled_dual"):
        for cid in range(n_te):
            per_rows.append({
                "system": s, "cond_idx": cid, "concept": f"objt{cid}",
                "reference": f"A red objt{cid} on a table.", "candidate_raw": f"A red objt{cid}.",
                "adequacy": 4.0 if cid < 2 else (2.0 if cid < 4 else 1.0),
                "clipscore": 0.6 if cid < 2 else 0.2,
                "object_hit": 1 if cid < 2 else 0,
            })
    pd.DataFrame(per_rows).to_csv(te_root / "per_caption.csv", index=False)
    pd.DataFrame([
        {"cond_idx": 0, "concept": "obgt0", "reference": "A red obgt0.", "gen__G3-0_upper_image": "A red obgt0.", "gen__G3-4_disentangled_dual": "A red obgt0."},
        {"cond_idx": 1, "concept": "obgt1", "reference": "A blue obgt1.", "gen__G3-0_upper_image": "A blue obgt1.", "gen__G3-4_disentangled_dual": "A cup."},
    ]).to_csv(g3_root / "val_captions.csv", index=False)

    # Monkeypatch transformers so no HF download is needed
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = type("AT", (), {"from_pretrained": staticmethod(lambda *a, **k: _TinyToyTok())})
    fake_tf.AutoModelForCausalLM = type("AM", (), {"from_pretrained": staticmethod(lambda *a, **k: _TinyToyLM(8, H))})
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    cfg = {
        "subject": subject,
        "experiment": {"seed": 2023, "output_root": str(tmp_path)},
        "paths": {
            "processed_dir": str(proc), "eeg_dir": str(eeg_dir), "eeg_test_file": "preprocessed_eeg_test.npy",
            "images_root": str(img_root), "features_dir": str(feat_dir), "captions_dir": str(cap_dir),
        },
        "gate3": {
            "tag": g3_tag, "gate2_tag": g2_tag, "captions_name": "simple",
            "n_mid_tokens": 4, "n_high_tokens": 4, "max_new_tokens": 8,
            "llm": {"name": "toy-lm", "dtype": "float32", "device": "cpu"},
            "prompt": {"instruction": "Describe.", "use_chat_template": False, "end_token": "<eos>"},
        },
    }
    meta = export_report_assets(cfg, trace_split="test", val_qual_conds=[0, 1])
    aroot = tmp_path / "results" / "exp_nvol" / subject / g3_tag / "report_assets"
    assert (aroot / "qual_manifest.json").exists()
    qm = json.loads((aroot / "qual_manifest.json").read_text())
    assert len(qm["entries"]) == 8  # 6 test + 2 val
    assert (aroot / "trace" / "trace_sample.npz").exists()
    assert (aroot / "trace" / "trace_sample.json").exists()
    assert (aroot / "trace" / "trace_image.jpg").exists()
    assert (aroot / "trace" / "stage1_audit.json").exists()
    assert len(meta["gate3"]["decoding"]["G3-4_disentangled_dual"]["steps"]) >= 1
    assert meta["npz_size_mb"] < 5.0

