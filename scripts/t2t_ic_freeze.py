#!/usr/bin/env python
"""Freeze the instance-contrastive pilot: run manifest, checkpoint hashes, per-epoch curves, HPC artifact list.

    python scripts/t2t_ic_freeze.py --seed 42 --epochs 10 --driver-logs ~/b2l_logs/ic/seed42

Reads the three arm directories on the cluster and writes small files under
results/t2t_instance_contrastive/seed<seed>/ (weights stay on the cluster; their paths and sha256 are recorded).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from b2l.t2t import ic_experiment as ic  # noqa: E402
from b2l.utils import git_info, now_str, sha256_file  # noqa: E402


def _cell(d: dict, scale: float = 100.0, digits: int = 1, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"{d['mean'] * scale:{sign}.{digits}f} [{d['ci95'][0] * scale:{sign}.{digits}f}, {d['ci95'][1] * scale:{sign}.{digits}f}]"


def summary_table(out: Path, epochs: int) -> str:
    """One page with the main numbers, rebuilt from the diagnosis and generation files."""
    lines = ["# Instance-contrastive pilot, seed 42: summary tables", "",
             "Rebuilt from the JSON files in this directory by `scripts/t2t_ic_freeze.py`. Validation split unless a "
             "table says otherwise; repeated trials of a picture averaged first; 95% intervals from 10,000 paired "
             "resamples of target pictures; they describe validation-picture sampling for training seed 42 only.", ""]

    def table(title: str, path: Path, note: str = "") -> None:
        if not path.exists():
            return
        rep = json.loads(path.read_text())
        first = next(iter(rep["runs"].values()))
        c = first["chance"]
        lines.extend([f"## {title}", "",
                      f"{rep['split']} split, {first['trials']} trials, {first['pictures']} target pictures. Chance: "
                      f"pairwise 50%, same-class Top-1 {c['chance_class_top1'] * 100:.1f}%, same-class MRR "
                      f"{c['chance_class_mrr']:.3f}, all-picture Top-5 {c['chance_global_top5'] * 100:.2f}%. {note}".strip(), "",
                      "| run | same-class pairwise win % | same-class Top-1 % | same-class MRR | all-picture Top-5 % | class accuracy % |",
                      "|---|---:|---:|---:|---:|---:|"])
        for run, e in rep["runs"].items():
            m = e["metrics"]
            lines.append(f"| {run} | {_cell(m['class_pairwise'])} | {_cell(m['class_top1'])} | {_cell(m['class_mrr'], 1, 3)} | "
                         f"{_cell(m['global_top5'])} | {_cell(m['acc'])} |")
        if rep["contrasts"]:
            lines.extend(["", "| paired difference | pairwise win (pp) | Top-1 (pp) | MRR | all-picture Top-5 (pp) | class accuracy (pp) |",
                          "|---|---:|---:|---:|---:|---:|"])
            for k, m in rep["contrasts"].items():
                lines.append(f"| {k} | {_cell(m['class_pairwise'], signed=True)} | {_cell(m['class_top1'], signed=True)} | "
                             f"{_cell(m['class_mrr'], 1, 3, True)} | {_cell(m['global_top5'], signed=True)} | {_cell(m['acc'], signed=True)} |")
        lines.append("")

    ep = f"{epochs:02d}"
    table("Selected Stage-1 checkpoints of groups A-E", out / "diagnosis_baseline_groups" / "diagnosis.json")
    table(f"Formal arms at epoch {epochs} (decision: R1 - R0 and R2 - R0)", out / f"diagnosis_pilot_epoch{ep}" / "diagnosis.json")
    table(f"Exploratory arms at epoch {epochs} (outside the decision rule)", out / f"diagnosis_sensitivity_epoch{ep}" / "diagnosis.json")
    table(f"Fit check on the training split, epoch {epochs} (exploratory)", out / f"diagnosis_sensitivity_epoch{ep}_trainsplit" / "diagnosis.json",
          "Candidates are the training pictures; this shows what each encoder has fitted, not what generalises.")
    gen = out / "generation" / "generation_report.md"
    if gen.exists():
        lines.append(gen.read_text().replace("# Paired generation report", "## Paired generation report", 1).replace("\n## ", "\n### "))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--target-ratio", type=float, default=0.2)
    ap.add_argument("--driver-logs")
    ap.add_argument("--extra-checkpoints", nargs="*", default=[], help="role=path pairs to hash as well")
    ap.add_argument("--extra-arms", nargs="*", default=[], help="exploratory arms to record as well, e.g. R2x10 R2x100")
    args = ap.parse_args()
    out = REPO / "results" / "t2t_instance_contrastive" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    base = ic.base_config(args.seed)
    root = Path(base["experiment"]["output_root"])
    src = ic.out_dir(base, args.seed)
    arms = ic.arm_runs(SimpleNamespace(seed=args.seed, epochs=args.epochs, temperature=args.temperature,
                                       target_ratio=args.target_ratio), ic.parse_extra(args.extra_arms))
    formal = list(ic.ARMS)
    audit = json.loads((src / "audit" / "audit.json").read_text())
    cal = json.loads((src / "calibration" / "calibration.json").read_text())
    init = ic.frozen_checkpoints(args.seed)["A/stage1/best.pt"]
    manifest = {
        "created": now_str(), "freeze_git": git_info(), "seed": args.seed, "b2l_root": str(root),
        "what": f"{args.epochs}-epoch fine-tuning of three arms from the selected Stage-1 checkpoint of group A "
                "(fresh optimizer and schedule); the test split is not evaluated",
        "init_checkpoint": {"path": init["path"], "sha256": init["sha256"], "sha256_on_disk": sha256_file(init["path"])},
        "data_sha256": audit["sha256"], "train_bank": audit["train_bank"], "clip_cache": audit["clip_cache"],
        "calibration": {"weights": cal["weights"], "temperature": cal["temperature"], "target_ratio": cal["target_ratio"],
                        "n_batches": cal["n_batches"], "train_bank_sha256": cal["train_bank"]["sha256"]},
        "arms": {}, "problems": [],
        "exploratory_arms": [a for a in arms if a not in formal],
        "exploratory_note": "arms named <arm>x<k> use k times the calibrated weight; they were added after the three "
                            "formal arms had been compared and are not part of the decision rule",
    }
    rows = []
    curves = []
    for arm, r in arms.items():
        res, ck = Path(r["results_dir"]), Path(r["checkpoint_dir"])
        summary = json.loads((res / "summary.json").read_text())
        dest = out / "arms" / arm
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("config.yaml", "metrics.csv", "summary.json", "train.log", "resume_key.json"):
            if (res / name).exists():
                shutil.copyfile(res / name, dest / name)
        with open(res / "metrics.csv", newline="") as f:
            metric_rows = list(csv.DictReader(f))
        curves += [{"arm": arm, **m} for m in metric_rows]
        files = sorted(ck.glob("epoch_*.pt")) + [ck / "best.pt", ck / "last.pt"] + sorted(ck.glob("resume_state_epoch_*.pt"))
        for path in files:
            rows.append({"role": f"{arm}/stage1/{path.name}", "sha256": sha256_file(path), "bytes": path.stat().st_size,
                         "path": str(path)})
        final = ck / f"epoch_{args.epochs:02d}.pt"
        tr = r["config"]["train"]
        manifest["arms"][arm] = {
            "name": r["name"], "results_dir": str(res), "checkpoint_dir": str(ck),
            "final_checkpoint": str(final), "final_checkpoint_sha256": sha256_file(final),
            "instance_contrastive": tr["instance_contrastive"],
            "train": {k: v for k, v in tr.items() if k != "instance_contrastive"},
            "git": summary["git"], "seed": summary["seed"], "epochs_run": len(metric_rows),
            "best_epoch_by_val_acc": summary["best_epoch"], "seconds_last_session": summary["seconds"],
            "init_checkpoint_sha256": summary["init_checkpoint_sha256"], "test_evaluated": summary["test"] is not None,
        }
        if len(metric_rows) != args.epochs:
            manifest["problems"].append(f"{arm}: {len(metric_rows)} epochs logged, expected {args.epochs}")
        if summary["init_checkpoint_sha256"] != init["sha256"]:
            manifest["problems"].append(f"{arm}: started from another checkpoint")
        if summary["test"] is not None:
            manifest["problems"].append(f"{arm}: the test split was evaluated")
    # Stage 3 of the arms that went on to generation: small files and the selected epoch
    manifest["stage3"] = {}
    for arm, r in arms.items():
        for run_dir in sorted(root.glob(f"results/t2t/{r['name']}_kd_teacher_*/*/clean/all/all")):
            if not (run_dir / "summary.json").exists():
                continue
            dest = out / "generation" / f"stage3_{arm}"
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("config.yaml", "metrics.csv", "summary.json", "train.log"):
                if (run_dir / name).exists():
                    shutil.copyfile(run_dir / name, dest / name)
            s3 = json.loads((run_dir / "summary.json").read_text())
            with open(run_dir / "metrics.csv", newline="") as f:
                hist = list(csv.DictReader(f))
            manifest["stage3"][arm] = {
                "results_dir": str(run_dir), "tag": run_dir.parents[3].name,
                "stage1_checkpoint": s3.get("stage1_checkpoint"), "stage1_checkpoint_sha256": s3.get("stage1_checkpoint_sha256"),
                "stage1_checkpoint_is_final_epoch": s3.get("stage1_checkpoint_sha256") == manifest["arms"][arm]["final_checkpoint_sha256"],
                "select_checkpoint": s3.get("select_checkpoint"), "checkpoint_selected": s3.get("checkpoint_selected"),
                "seed": s3.get("seed"), "git": s3.get("git"), "history": hist,
            }
            if not manifest["stage3"][arm]["stage1_checkpoint_is_final_epoch"]:
                manifest["problems"].append(f"{arm}: Stage 3 was not run on the epoch-{args.epochs} encoder")
    shared = [{k: v for k, v in manifest["arms"][a]["train"].items()} for a in arms]
    manifest["arms_share_all_other_train_settings"] = all(s == shared[0] for s in shared)
    manifest["formal_arms_share_code_commit"] = len({manifest["arms"][a]["git"]["commit"] for a in formal}) == 1
    manifest["code_commits"] = {a: manifest["arms"][a]["git"]["commit"] for a in arms}
    if not manifest["arms_share_all_other_train_settings"]:
        manifest["problems"].append("arms differ in a train setting other than the contrastive term")
    for item in args.extra_checkpoints:
        role, path = item.split("=", 1)
        rows.append({"role": role, "sha256": sha256_file(path), "bytes": Path(path).stat().st_size, "path": path})
    with open(out / "checkpoints_sha256.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["role", "sha256", "bytes", "path"])
        w.writeheader()
        w.writerows(rows)
    with open(out / "training_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0].keys()))
        w.writeheader()
        w.writerows(curves)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    (out / "summary_table.md").write_text(summary_table(out, args.epochs), encoding="utf-8")
    # what stays on the cluster
    listing = [f"# HPC artifacts of the instance-contrastive pilot, sizes on {now_str()[:10]}, paths relative to {root}"]
    targets = [Path(r["checkpoint_dir"]) for r in arms.values()] + [Path(r["results_dir"]) for r in arms.values()] + [src]
    targets += sorted(root.glob(f"checkpoints/t2t/stage1/ic_*_s{args.seed}_*")) + sorted(root.glob(f"results/t2t/stage1/ic_*_s{args.seed}_*"))
    targets += sorted(root.glob(f"checkpoints/t2t/ic_*_s{args.seed}_*")) + sorted(root.glob(f"results/t2t/ic_*_s{args.seed}_*"))
    seen = set()
    for t in targets:
        if t in seen or not t.exists():
            continue
        seen.add(t)
        size = subprocess.run(["du", "-sh", str(t)], capture_output=True, text=True).stdout.split("\t")[0]
        listing.append(f"{size}\t{t.relative_to(root)}")
    listing.append("# formal arms: " + ", ".join(arms[a]["name"] for a in formal))
    if len(arms) > len(formal):
        listing.append("# exploratory arms (outside the decision rule): " + ", ".join(r["name"] for a, r in arms.items() if a not in formal))
    listing.append("# other ic_*_s<seed>_* Stage-1 directories are 1-epoch smoke runs; ic_*_kd_teacher_* hold Stage 3 and captions")
    if args.driver_logs:
        logs = Path(args.driver_logs).expanduser()
        listing.append(f"# step logs: {logs} ({len(list(logs.glob('*.log')))} files)")
        (out / "driver").mkdir(exist_ok=True)
        for name in ("STATUS.log", "calibrate.log", "audit.log", "compare.log", "diagnose.log"):
            if (logs / name).exists():
                shutil.copyfile(logs / name, out / "driver" / name)
    (out / "hpc_artifacts.txt").write_text("\n".join(listing) + "\n")
    print(json.dumps({"arms": {a: m["name"] for a, m in manifest["arms"].items()}, "problems": manifest["problems"],
                      "checkpoints_hashed": len(rows)}, indent=1))
    if manifest["problems"]:
        raise SystemExit("freeze found problems")


if __name__ == "__main__":
    main()
