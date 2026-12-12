#!/usr/bin/env python
"""Stage 2 — EEG 整理与数据划分.

1. average repetitions per condition (train 4, test 80) -> N x 1 x 63 x 250 float32
2. fixed split of the original training partition (seed 2023): 15,800 train / 740 val
   (split file lives in git: splits/train_val_seed2023_<mode>.json); 200 test conditions stay separate
3. optional channel z-score with statistics from the train subset only

Outputs ($B2L_ROOT/data/processed/<subject>/): eeg_train_avg.npy, eeg_test_avg.npy,
stage2_report.json, [norm_stats.npz]

Usage:
    python scripts/stage2_prepare_eeg.py --config configs/stage2_prepare.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from b2l.config import load_config, repo_path  # noqa: E402
from b2l.data.preprocess import average_repetitions, channel_stats, load_or_create_split  # noqa: E402
from b2l.data.things_eeg2 import load_eeg_dict  # noqa: E402
from b2l.utils import load_json, now_str, save_json, sha256_array  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage2_prepare.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--allow-failed-audit", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    P, E, S, PR = cfg["paths"], cfg["expected"], cfg["split"], cfg["prepare"]
    proc = Path(P["processed_dir"])

    audit = load_json(proc / "stage1_audit.json")
    if not audit["ok"] and not args.allow_failed_audit:
        print("[stage2] stage 1 audit FAILED — fix it first (or pass --allow-failed-audit)")
        return 1
    man_tr = pd.read_csv(proc / "manifest_train.csv")
    man_te = pd.read_csv(proc / "manifest_test.csv")

    report = {"created": now_str(), "subject": cfg["subject"], "time_window": PR["time_window"],
              "normalize": PR["normalize"], "checks": []}

    def check(name, cond, detail=""):
        report["checks"].append({"check": name, "ok": bool(cond), "detail": detail})
        print(f"  [{'OK ' if cond else 'BAD'}] {name} {detail}")
        if not cond:
            raise SystemExit(f"[stage2] check failed: {name}")

    eeg_dir = Path(P["eeg_dir"])
    tw = tuple(PR["time_window"])
    for part, fname, man, n_rep in (("train", P["eeg_train_file"], man_tr, E["train_reps"]),
                                    ("test", P["eeg_test_file"], man_te, E["test_reps"])):
        print(f"[stage2] {part}: loading {fname}")
        x = load_eeg_dict(eeg_dir / fname)["preprocessed_eeg_data"]
        check(f"{part} raw shape", x.shape == (len(man), n_rep, E["n_channels"], E["n_times"]), str(x.shape))
        avg = average_repetitions(x, tw)
        del x
        exp_shape = (len(man), 1, E["n_channels"], tw[1] - tw[0])
        check(f"{part} averaged shape == N x 1 x C x T", avg.shape == exp_shape, str(avg.shape))
        check(f"{part} averaged values finite", bool(np.isfinite(avg).all()))
        np.save(proc / f"eeg_{part}_avg.npy", avg)
        report[part] = {"shape": list(avg.shape), "mean": float(avg.mean()), "std": float(avg.std()),
                        "sha256": sha256_array(avg), "reps_averaged": n_rep}
        if part == "train":
            avg_tr = avg
        else:
            del avg

    split_path = repo_path(S["split_file"])
    split, created = load_or_create_split(split_path, len(man_tr), S["n_val"], S["seed"], S["mode"],
                                          man_tr["concept_idx"].to_numpy())
    check("split sizes", (split["n_train"], split["n_val"]) == (len(man_tr) - S["n_val"], S["n_val"]),
          f"train {split['n_train']} / val {split['n_val']} / test {len(man_te)}")
    if S["mode"] == "concept":
        tr_c = set(man_tr.loc[split["train_idx"], "concept"])
        va_c = set(man_tr.loc[split["val_idx"], "concept"])
        check("concept split: val concepts unseen in train", not (tr_c & va_c), f"{len(va_c)} val concepts")
    report["split"] = {k: split[k] for k in ("seed", "mode", "n_total", "n_train", "n_val", "train_hash", "val_hash")}
    report["split"]["file"] = str(split_path)
    report["split"]["created_now"] = created
    report["n_test"] = len(man_te)

    if PR["normalize"] == "channel_zscore":
        mean, std = channel_stats(avg_tr, np.asarray(split["train_idx"]))
        np.savez(proc / "norm_stats.npz", mean=mean, std=std)
        report["norm_stats"] = "computed on train subset only"
    elif PR["normalize"] != "none":
        raise SystemExit(f"unknown prepare.normalize: {PR['normalize']}")

    save_json(report, proc / "stage2_report.json")
    print(f"[stage2] OK -> {proc}")
    if created:
        print(f"[stage2] NEW split file written: {split_path}  -> git add + commit it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
