"""Stage 5: evaluate the validation-selected EEG models on the 200 held-out test conditions (retrieval).

Forward pass only. Each selected checkpoint is evaluated once; the evaluation is appended to a ledger and a
second evaluation of the same tag is refused unless forced, so the test split is not used for tuning.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data.datasets import load_features_checked
from .eval_report import analyze_run, compare_runs, comparison_markdown, write_run_files
from .models import EEGAligner
from .retrieval_stats import rank_matrix, rank_metrics
from .utils import get_logger, git_info, now_str, save_json, sha256_file

MIDTERM_NOTE = ("Reference only: the midterm report gave Top-1 / Top-3 / Top-5 = 13.0% / 20.5% / 33.5% for route A "
                "(Subject 01, 20 epochs) with code and feature files that no longer exist, so it is not the same pipeline.")


def load_test_data(cfg: dict):
    """Averaged test EEG (N,1,C,T), unit-normalised CLIP image vectors (N,D), manifest. Never loads training data."""
    proc = Path(cfg["paths"]["processed_dir"])
    man = pd.read_csv(proc / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)
    eeg = np.load(proc / "eeg_test_avg.npy").astype(np.float32)
    if eeg.shape[0] != len(man):
        raise ValueError(f"test EEG rows {eeg.shape[0]} != manifest rows {len(man)}")
    if cfg["prepare"]["normalize"] == "channel_zscore":
        st = np.load(proc / "norm_stats.npz")
        eeg = (eeg - st["mean"][None, None, :, None]) / st["std"][None, None, :, None]
    feats = load_features_checked(cfg, "test", man)
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    return eeg, feats.astype(np.float32), man


@torch.no_grad()
def embed(model: EEGAligner, eeg: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    return model.embed(torch.from_numpy(eeg).to(device)).cpu().numpy()


def run_stage5(cfg: dict, tag: str | None = None, force: bool = False) -> int:
    ecfg = cfg.get("eval", {})
    tag = tag or ecfg.get("tag") or cfg["experiment"].get("tag")
    subject = cfg["subject"]
    root = Path(cfg["experiment"]["output_root"])
    s4 = root / "results" / "stage4" / subject
    out_root = root / "results" / "stage5" / subject
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("stage5", out / "eval.log")

    sel_path = s4 / f"selected_{tag}.json"
    if not sel_path.exists():
        log.info(f"{sel_path} not found — run scripts/stage4_select.py first")
        return 1
    selected = json.loads(sel_path.read_text())

    ledger = out_root / "test_evaluations.jsonl"
    previous = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()] if ledger.exists() else []
    if any(p["tag"] == tag for p in previous) and not force:
        log.info(f"tag {tag} was already evaluated on the test split (see {ledger}). The stored result is the "
                 "fixed one; pass --force only if the earlier evaluation was invalid.")
        return 3

    dev = torch.device(ecfg.get("device", "cpu"))
    ks = tuple(ecfg.get("ks", [1, 3, 5, 10]))
    n_boot, n_perm, seed = int(ecfg.get("n_boot", 10000)), int(ecfg.get("n_perm", 10000)), int(ecfg.get("seed", 2023))
    eeg, y, man = load_test_data(cfg)
    log.info(f"test EEG {eeg.shape} (std {eeg.std():.4f}), candidates {y.shape}, tag {tag}, device {dev}")

    runs, untrained = {}, None
    for route, sel in selected["selected"].items():
        name, ckpt_path = sel["name"], Path(sel["checkpoint_best"])
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        ccfg = ckpt["config"]
        for key in ("prepare",):
            if ccfg[key] != cfg[key]:
                raise ValueError(f"{name}: checkpoint was trained with {key}={ccfg[key]}, evaluation uses {cfg[key]}")
        if ccfg["features"]["name"] != cfg["features"]["name"]:
            raise ValueError(f"{name}: checkpoint targets {ccfg['features']['name']}, evaluation uses {cfg['features']['name']}")
        model = EEGAligner.from_config(ccfg["model"]).to(dev)
        model.load_state_dict(ckpt["model"])
        z = embed(model, eeg, dev)

        if untrained is None:                      # same architecture for every route -> compute once
            torch.manual_seed(seed)
            zu = embed(EEGAligner.from_config(ccfg["model"]).to(dev), eeg, dev)
            Ru = rank_matrix(zu.astype(np.float64) @ y.astype(np.float64).T)
            untrained = rank_metrics(Ru[np.arange(len(Ru)), np.arange(len(Ru))], ks)

        tau = float(ccfg["loss"].get("temperature", 0.07))
        part, df, sim = analyze_run(z, y, man, ks, n_boot, n_perm, seed, tau)
        part["controls"]["untrained_model"] = untrained
        vm = ckpt.get("metrics", {})
        summary = {
            "name": name, "route": route, "tag": tag, "subject": subject,
            "checkpoint": str(ckpt_path), "checkpoint_sha256": sha256_file(ckpt_path),
            "checkpoint_epoch": int(ckpt["epoch"]), "selected_by": selected["select_by"], "lr": sel.get("lr"),
            "validation_at_selection": {k: vm[k] for k in ("val_top1", "val_top5", "val_mrr", "val_median_rank",
                                                           "val_cos") if k in vm},
            **part,
            "input": {"eeg_shape": list(eeg.shape), "eeg_std": float(eeg.std()),
                      "note": "test EEG is the average of 80 repetitions; training EEG averages 4"},
            "protocol": "forward pass only; checkpoint chosen on the validation split; evaluated once",
            "torch": torch.__version__, "git": git_info(), "created": now_str(),
        }
        run_dir = out / name
        write_run_files(run_dir, name, summary, df, sim, int(ecfg.get("n_error_cases", 25)))
        np.savez_compressed(run_dir / "test_predictions.npz", z_eeg=z.astype(np.float32),
                            sim=sim.astype(np.float32), rank=df["rank"].to_numpy(),
                            cond_idx=man["cond_idx"].to_numpy())
        m = summary["metrics"]
        log.info(f"{name}: top1 {m['top1']:.3f} top3 {m.get('top3', float('nan')):.3f} top5 {m.get('top5', float('nan')):.3f} "
                 f"mrr {m['mrr']:.3f} median rank {m['median_rank']:.0f}")
        runs[name] = {"summary": summary, "df": df}

    comp = compare_runs(runs, n_boot, seed)
    save_json({"tag": tag, "subject": subject, **comp,
               "summaries": {n: {k: r["summary"][k] for k in ("route", "metrics", "ci95", "chance", "checkpoint_epoch")}
                             for n, r in runs.items()}, "created": now_str()}, out / "comparison.json")
    md = comparison_markdown(tag, subject, runs, comp, MIDTERM_NOTE)
    (out / "comparison.md").write_text(md)
    log.info("\n" + md)

    record = {"time": now_str(), "tag": tag, "subject": subject,
              "rerun": any(p["tag"] == tag for p in previous),
              "git": git_info(),
              "runs": {n: {"checkpoint_sha256": r["summary"]["checkpoint_sha256"],
                           "checkpoint_epoch": r["summary"]["checkpoint_epoch"],
                           **{k: r["summary"]["metrics"][k] for k in r["summary"]["metrics"] if k.startswith("top") or k == "mrr"}}
                       for n, r in runs.items()}}
    with open(ledger, "a") as f:
        f.write(json.dumps(record) + "\n")
    log.info(f"logged in {ledger}; files -> {out}")
    return 0
