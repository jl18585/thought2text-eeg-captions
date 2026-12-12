#!/usr/bin/env python
"""Freeze the finished token-KD runs of one seed: manifest, table, checkpoint hashes, small files.

Reads only what the runs wrote under $B2L_ROOT (resolved configs, summaries, logs, checkpoints, control
captions). Nothing is retrained and nothing under $B2L_ROOT is changed. Large files stay on the cluster;
their sha256 and path go into the manifest.

    python scripts/t2t_kd_freeze.py --seed 42            # writes results/t2t_kd/seed42/
    python scripts/t2t_kd_freeze.py --seed 42 --check    # also compare with the numbers reported on 2026-11-30
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from b2l.utils import sha256_file  # noqa: E402

GROUP_LOSS = {
    "A": "0.5*MSE(z, v) + 0.5*CE(label)  [original clean Stage-1 path, no token objective]",
    "B": "reg_weight*Huber_delta(z, v) + 0.5*CE(label)",
    "C": "token_weight*T^2*KL(teacher(v) || student(z)) per answer token + 0.5*CE(label)",
    "D": "reg_weight*Huber_delta(z, v) + token_weight*T^2*KL(teacher(v) || student(z)) + 0.5*CE(label)",
    "E": "reg_weight*Huber_delta(z, v) + token_weight*CE(caption tokens | z) + 0.5*CE(label)",
    "F": "reg_weight*Huber_delta(z, v) + token_weight*T^2*KL(teacher(v_other_same_class) || student(z)) + 0.5*CE(label)",
}

# Numbers reported to the user on 2026-11-30 (read from the step logs), for --check.
REPORTED_SEED42 = {  # strings keep the precision each number was reported with
    "A": dict(best_epoch="54", val_acc="55.5", test_acc="54.15", test_mse="0.233", test_cos="0.595", s3_init="1.819", s3_min="1.380"),
    "B": dict(best_epoch="49", val_acc="56.0", test_acc="52.79", test_mse="0.685", test_cos="0.212", s3_init="2.584", s3_min="1.467"),
    "C": dict(best_epoch="66", val_acc="54.3", test_acc="51.89", test_mse="15.0", test_cos="0.537", s3_init="1.423", s3_min="1.329"),
    "D": dict(best_epoch="57", val_acc="55.5", test_acc="53.95", test_mse="0.508", test_cos="0.622", s3_init="1.443", s3_min="1.368"),
    "E": dict(best_epoch="47", val_acc="57.5", test_acc="55.46", test_mse="0.590", test_cos="0.457", s3_init="1.403", s3_min="1.377"),
}


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def read_yaml(p: Path):
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def file_entry(p: Path, role: str, with_hash: bool = True) -> dict:
    return {"role": role, "path": str(p), "bytes": p.stat().st_size,
            "sha256": sha256_file(p) if with_hash else None}


def s3_init_from_log(log: Path) -> float | None:
    m = re.findall(r"\[Stage3-EEG\(all\)\] epoch 0 \(init\) \| val_loss=([0-9.]+)", log.read_text(errors="replace"))
    return float(m[-1]) if m else None


def no_nan(obj):
    if isinstance(obj, float) and obj != obj:
        return None
    if isinstance(obj, dict):
        return {k: no_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [no_nan(v) for v in obj]
    return obj


def clean_history(hist: list[dict]) -> list[dict]:
    """NaN (the epoch-0 train loss) is not valid JSON; store it as null."""
    return [{k: (None if isinstance(v, float) and v != v else v) for k, v in h.items()} for h in hist]


def copy_small(src: Path, dst: Path, limit: int = 3_000_000) -> bool:
    if not src.is_file() or src.stat().st_size > limit:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100, help="Stage-1 budget that identifies the formal runs")
    ap.add_argument("--groups", default="ABCDE")
    ap.add_argument("--root", default=os.environ.get("B2L_ROOT", ""))
    ap.add_argument("--out", default=None)
    ap.add_argument("--driver-logs", default=None, help="directory with the driver STATUS.log and step logs")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    if not (root / "results" / "t2t").is_dir():
        sys.exit(f"no results under {root}; set B2L_ROOT or --root")
    out = Path(args.out) if args.out else REPO / "results" / "t2t_kd" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    runs, hashes, problems = {}, [], []
    for s1_res in sorted((root / "results/t2t/stage1").glob(f"kd_?_s{args.seed}_*")):
        group = s1_res.name.split("_")[1]
        if group not in args.groups or not (s1_res / "summary.json").is_file():
            continue
        cfg = read_yaml(s1_res / "config.yaml")
        if int(cfg["train"]["epochs"]) != args.epochs:
            continue                                    # 1-epoch pilot directories
        if group in runs:
            problems.append(f"more than one {args.epochs}-epoch Stage-1 run for group {group}: {s1_res.name}")
            continue
        summ = read_json(s1_res / "summary.json")
        tok = cfg["train"].get("token_objective") or {}
        s1_ckpt = root / "checkpoints/t2t/stage1" / s1_res.name
        run = {
            "group": group, "seed": int(cfg["experiment"]["seed"]), "stage1_name": s1_res.name,
            "objective": GROUP_LOSS[group],
            "stage1": {
                "protocol": summ["protocol"], "git": summ.get("git"), "created": summ.get("created"),
                "seconds_last_session": summ.get("seconds"),
                "train": {k: v for k, v in cfg["train"].items() if k != "token_objective"},
                "token_objective": {k: tok.get(k) for k in (
                    "group", "delta", "reg_weight", "token_weight", "temperature", "microbatch", "pair_seed",
                    "teacher", "teacher_sha256", "split_sha256", "llm", "dtype")} if tok else None,
                "selection": "epoch with the highest validation classification accuracy",
                "best_epoch": summ["best_epoch"], "best_val": summ["best_val"], "test": summ["test"],
                "split_counts": summ["split_counts"], "data": cfg["data"],
                "results_dir": str(s1_res), "checkpoint_dir": str(s1_ckpt),
            },
        }
        for nm in ("best.pt", "last.pt"):
            if (s1_ckpt / nm).is_file():
                e = file_entry(s1_ckpt / nm, f"{group}/stage1/{nm}")
                hashes.append(e)
                run["stage1"][f"sha256_{nm.split('.')[0]}"] = e["sha256"]
        for nm in ("config.yaml", "summary.json", "metrics.csv", "train.log", "resume_key.json"):
            copy_small(s1_res / nm, out / group / "stage1" / nm)

        s23 = sorted((root / "results/t2t").glob(f"{s1_res.name}_kd_teacher_*/*/clean/all/all/summary.json"))
        if len(s23) != 1:
            problems.append(f"group {group}: expected one Stage-3 summary, found {len(s23)}")
        else:
            s3_dir = s23[0].parent
            s3 = read_json(s23[0])
            s3cfg = read_yaml(s3_dir / "config.yaml")
            hist = [h for h in s3["stage3"]["history"] if int(h.get("epoch", 0)) >= 1]
            best = min(hist, key=lambda h: h["val_loss"])
            proto = s3cfg.get("resolved_protocol", {})
            tag = s3["tag"]
            ck = Path(s3["checkpoint_selected"]).parent
            run["stage3"] = {
                "tag": tag, "llm": s3["llm"], "git": s3.get("git"), "created": s3.get("created"),
                "select_checkpoint": s3["select_checkpoint"],
                "selection": "projector epoch with the lowest validation loss" if s3["select_checkpoint"] == "best"
                             else "last projector epoch",
                "stage1_checkpoint": s3["stage1_checkpoint"], "stage1_checkpoint_sha256": s3["stage1_checkpoint_sha256"],
                "stage1_sha_matches": s3["stage1_checkpoint_sha256"] == run["stage1"].get("sha256_best"),
                "stage2": s3["stage2"],
                "shared_image_projector": s3cfg["train"].get("shared_image_projector"),
                "shared_image_projector_sha256": s3cfg["train"].get("shared_image_projector_sha256"),
                "train": {k: v for k, v in s3cfg["train"].items() if not k.startswith("shared_image_projector")},
                "seed": s3cfg["experiment"].get("seed"),
                "val_loss_init": next((h["val_loss"] for h in s3["stage3"]["history"] if int(h.get("epoch", -1)) == 0),
                                      s3_init_from_log(s3_dir / "train.log")),
                "history": clean_history(s3["stage3"]["history"]), "best_epoch": int(best["epoch"]), "val_loss_best": best["val_loss"],
                "train_filter": s3["stage3"]["train_filter"], "val_filter": s3["stage3"]["val_filter"],
                "decoding": proto.get("decoding"), "prompts": proto.get("prompt"), "loss": proto.get("loss"),
                "results_dir": str(s3_dir), "checkpoint_dir": str(ck),
            }
            for nm in ("projector_best.pt", "projector_last.pt"):
                if (ck / nm).is_file():
                    e = file_entry(ck / nm, f"{group}/stage3/{nm}")
                    hashes.append(e)
                    run["stage3"][f"sha256_{nm.split('.')[0]}"] = e["sha256"]
            for nm in ("config.yaml", "summary.json", "metrics.csv", "train.log"):
                copy_small(s3_dir / nm, out / group / "stage3" / nm)
            ctl = s3_dir.parent / "controls"
            run["controls"] = []
            for f in sorted(ctl.glob("*")) if ctl.is_dir() else []:
                if f.suffix in (".jsonl", ".json"):
                    entry = file_entry(f, f"{group}/controls/{f.name}")
                    entry["copied"] = copy_small(f, out / group / "controls" / f.name, limit=8_000_000)
                    if f.suffix == ".jsonl":
                        entry["rows"] = sum(1 for _ in f.open())
                    run["controls"].append(entry)
        runs[group] = run

    missing = [g for g in args.groups if g not in runs]
    if missing:
        problems.append(f"no finished {args.epochs}-epoch run for groups {missing}")

    # ---- shared teacher, split, decoding: must be identical across groups ----
    teachers = {(r["stage3"].get("shared_image_projector"), r["stage3"].get("shared_image_projector_sha256"))
                for r in runs.values() if "stage3" in r}
    shared = {"consistent": {}}
    teacher_info = None
    if len(teachers) == 1:
        tpath, tsha = next(iter(teachers))
        tp = Path(tpath)
        actual = sha256_file(tp) if tp.is_file() else None
        teacher_info = {"path": tpath, "sha256_recorded_in_stage3_config": tsha, "sha256_on_disk": actual,
                        "bytes": tp.stat().st_size if tp.is_file() else None,
                        "trained_with_seed": 42, "image_only": True}
        if tp.is_file():
            hashes.append({"role": "teacher/stage2_shared/projector_best.pt", "path": tpath,
                           "bytes": tp.stat().st_size, "sha256": actual})
            tlog = tp.parents[1] / "all" / "all" / "train.log"
            tlog = Path(str(tlog).replace("/checkpoints/", "/results/"))
            copy_small(tlog, out / "teacher" / "train.log")
            teacher_info["train_log"] = str(tlog)
        if actual != tsha:
            problems.append("teacher sha256 on disk differs from the one recorded in the Stage-3 configs")
    else:
        problems.append(f"groups do not share one teacher: {sorted(map(str, teachers))}")
    shared["teacher"] = teacher_info

    def same(label, values):
        vals = {json.dumps(v, sort_keys=True, default=str) for v in values}
        shared["consistent"][label] = len(vals) == 1
        if len(vals) != 1:
            problems.append(f"{label} differs between groups")
        return json.loads(next(iter(vals))) if len(vals) == 1 else sorted(vals)

    with3 = [r for r in runs.values() if "stage3" in r]
    shared["teacher_sha256_in_token_objective"] = same(
        "teacher sha256 used by the token objective (C/D/E)",
        [r["stage1"]["token_objective"]["teacher_sha256"] for r in runs.values()
         if r["stage1"]["token_objective"] and r["group"] in "CDEF"] or [None])
    shared["split_sha256_in_token_objective"] = same(
        "split sha256 recorded by the token objective",
        [r["stage1"]["token_objective"]["split_sha256"] for r in runs.values() if r["stage1"]["token_objective"]] or [None])
    shared["data"] = same("data section", [r["stage1"]["data"] for r in runs.values()])
    split_path = Path(shared["data"]["splits_all_path"]) if isinstance(shared["data"], dict) else None
    shared["split_sha256_on_disk"] = sha256_file(split_path) if split_path and split_path.is_file() else None
    shared["split_counts"] = same("split counts", [r["stage1"]["split_counts"] for r in runs.values()])
    shared["stage1_budget"] = same("Stage-1 train settings (without the token objective)",
                                   [r["stage1"]["train"] for r in runs.values()])
    shared["stage3_train"] = same("Stage-3 train settings", [r["stage3"]["train"] for r in with3])
    shared["stage3_select_checkpoint"] = same("Stage-3 selection rule", [r["stage3"]["select_checkpoint"] for r in with3])
    shared["decoding"] = same("decoding parameters", [r["stage3"]["decoding"] for r in with3])
    shared["prompts"] = same("prompt templates", [r["stage3"]["prompts"] for r in with3])
    shared["code_commit"] = same("git commit recorded by the runs",
                                 [r["stage1"]["git"]["commit"] for r in runs.values()] +
                                 [r["stage3"]["git"]["commit"] for r in with3])
    shared["working_tree_dirty"] = sorted({bool(r["stage1"]["git"].get("dirty")) for r in runs.values()} |
                                          {bool(r["stage3"]["git"].get("dirty")) for r in with3})
    for r in with3:
        if not r["stage3"]["stage1_sha_matches"]:
            problems.append(f"group {r['group']}: Stage 3 was trained on a different Stage-1 checkpoint")

    # ---- table ----
    rows = []
    for g in args.groups:
        if g not in runs:
            continue
        r, s1 = runs[g], runs[g]["stage1"]
        tok = s1["token_objective"] or {}
        s3 = r.get("stage3", {})
        rows.append({
            "group": g, "seed": r["seed"],
            "reg": "MSE" if g == "A" else ("none" if g == "C" else "Huber"),
            "reg_weight": s1["train"]["mse_weight"] if g == "A" else (None if g == "C" else tok.get("reg_weight")),
            "huber_delta": None if g in "AC" else tok.get("delta"),
            "token_term": {"C": "KL", "D": "KL", "E": "caption CE", "F": "KL (wrong image)"}.get(g, "none"),
            "token_weight": tok.get("token_weight") if g in "CDEF" else None,
            "kl_temperature": tok.get("temperature") if g in "CDF" else None,
            "ce_weight": s1["train"]["ce_weight"], "microbatch": tok.get("microbatch") if g in "CDEF" else None,
            "s1_best_epoch": s1["best_epoch"],
            "val_acc_pct": round(100 * s1["best_val"]["acc"], 2), "test_acc_pct": round(100 * s1["test"]["acc"], 2),
            "val_mse": round(s1["best_val"]["mse"], 4), "val_cos": round(s1["best_val"]["cos_sim"], 4),
            "test_mse": round(s1["test"]["mse"], 4), "test_cos": round(s1["test"]["cos_sim"], 4),
            "s3_val_loss_init": round(s3["val_loss_init"], 4) if s3.get("val_loss_init") is not None else None,
            "s3_best_epoch": s3.get("best_epoch"),
            "s3_val_loss_best": round(s3["val_loss_best"], 4) if s3 else None,
            "s1_best_sha256": s1.get("sha256_best"), "s3_selected_sha256": s3.get("sha256_projector_best"),
        })
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out / "checkpoints_sha256.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["role", "sha256", "bytes", "path"])
        w.writeheader()
        w.writerows({k: h[k] for k in ("role", "sha256", "bytes", "path")} for h in hashes)

    check_rows, check_ok = [], None
    if args.check and args.seed == 42:
        check_ok = True
        for row in rows:
            rep = REPORTED_SEED42.get(row["group"])
            if not rep:
                continue
            got = dict(best_epoch=row["s1_best_epoch"], val_acc=row["val_acc_pct"], test_acc=row["test_acc_pct"],
                       test_mse=row["test_mse"], test_cos=row["test_cos"],
                       s3_init=row["s3_val_loss_init"], s3_min=row["s3_val_loss_best"])
            for k, v in rep.items():
                d = len(v.split(".")[1]) if "." in v else 0
                ok = got[k] is not None and f"{float(got[k]):.{d}f}" == v
                check_ok &= ok
                check_rows.append({"group": row["group"], "quantity": k, "reported": v, "from_files": got[k], "agree": ok})
        with open(out / "check_against_reported.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(check_rows[0].keys()))
            w.writeheader()
            w.writerows(check_rows)

    if args.driver_logs and Path(args.driver_logs).is_dir():
        for f in sorted(Path(args.driver_logs).glob("STATUS*")):
            copy_small(f, out / "driver" / f.name)

    manifest = {"seed": args.seed, "stage1_epochs": args.epochs, "b2l_root": str(root), "shared": shared,
                "runs": runs, "problems": problems, "check_against_reported": check_ok}
    (out / "manifest.json").write_text(json.dumps(no_nan(manifest), indent=2, sort_keys=True, default=str), encoding="utf-8")

    def fmt(v, nd=3):
        return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    md = [f"# Token-KD runs, seed {args.seed}: frozen table", "",
          "Rebuilt from each run's `summary.json`, `config.yaml` and `train.log` by `scripts/t2t_kd_freeze.py`.",
          "One run per group; no confidence intervals. Stage-3 validation loss is the teacher-forced caption",
          "cross-entropy with the true class label in the prompt.", "",
          "| group | regression term (weight, δ) | token term (weight, T) | Stage-1 epoch | val acc % | test acc % | "
          "test mse | test cos | Stage-3 val loss before adaptation | Stage-3 best epoch | Stage-3 best val loss |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        reg = "none" if r["reg"] == "none" else f"{r['reg']} ({fmt(r['reg_weight'])}" + (
            f", δ={fmt(r['huber_delta'])})" if r["huber_delta"] is not None else ")")
        tokt = "none" if r["token_term"] == "none" else f"{r['token_term']} ({fmt(r['token_weight'])}" + (
            f", T={fmt(r['kl_temperature'])})" if r["kl_temperature"] is not None else ")")
        md.append(f"| {r['group']} | {reg} | {tokt} | {r['s1_best_epoch']} | {r['val_acc_pct']:.2f} | "
                  f"{r['test_acc_pct']:.2f} | {r['test_mse']:.3f} | {r['test_cos']:.3f} | "
                  f"{fmt(r['s3_val_loss_init'], 4)} | {fmt(r['s3_best_epoch'])} | {fmt(r['s3_val_loss_best'], 4)} |")
    md += ["", "Every group also has the 40-way classification cross-entropy with weight "
           f"{rows[0]['ce_weight']}.", "", "## Shared settings", ""]
    md.append(f"- Code commit recorded by the runs: `{shared['code_commit']}`; working tree dirty: {shared['working_tree_dirty']}")
    if teacher_info:
        md.append(f"- Image teacher (frozen Stage-2 projector, trained once with seed 42): sha256 `{teacher_info['sha256_on_disk']}`")
    md.append(f"- Split file sha256: `{shared['split_sha256_on_disk']}`; split counts: {shared['split_counts']}")
    md.append(f"- Stage-3 selection: `select_checkpoint: {shared['stage3_select_checkpoint']}`; decoding: `{json.dumps(shared['decoding'])}`")
    md.append(f"- Identical across groups: " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in shared["consistent"].items()))
    md += ["", "## Problems found", ""] + ([f"- {p}" for p in problems] or ["- none"])
    if check_rows:
        bad = [c for c in check_rows if not c["agree"]]
        md += ["", "## Check against the numbers reported on 2026-11-30", "",
               f"{len(check_rows) - len(bad)} of {len(check_rows)} values agree after rounding to the reported precision."]
        md += [f"- group {c['group']} {c['quantity']}: reported {c['reported']}, files give {c['from_files']}" for c in bad]
    (out / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
