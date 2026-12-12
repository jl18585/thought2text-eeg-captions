#!/usr/bin/env python
"""Stage 4 — 在同一 tag 的多次运行（例如学习率搜索）里，为每条路线挑出验证集表现最好的一次.

Reads   $B2L_ROOT/results/stage4/<subject>/*/summary.json   (only runs whose `tag` matches)
Writes  $B2L_ROOT/results/stage4/<subject>/selected_<tag>.json   chosen run per route (stage 5 reads this)
        $B2L_ROOT/results/stage4/<subject>/sweep_<tag>.md        table of all candidate runs

Selection uses each run's own monitored validation metric (`select_by`); the test set is never read.

Usage:
    python scripts/stage4_select.py                 # tag from configs/stage4_base.yaml
    python scripts/stage4_select.py --tag v2_40ep
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.utils import now_str, save_json  # noqa: E402


def pct(x):
    return f"{100 * x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage4_base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    tag = args.tag or cfg["experiment"].get("tag")
    res = Path(cfg["experiment"]["output_root"]) / "results" / "stage4" / cfg["subject"]

    runs = []
    for f in sorted(res.glob("*/summary.json")):
        s = json.loads(f.read_text())
        if s.get("tag") == tag:
            runs.append(s)
    if not runs:
        print(f"[select] no runs with tag={tag} under {res}")
        return 1
    metrics = {s["select_by"] for s in runs}
    if len(metrics) != 1:
        print(f"[select] runs with tag={tag} monitor different metrics {metrics}; cannot compare")
        return 1
    select_by, mode = runs[0]["select_by"], runs[0]["select_mode"]
    sign = 1.0 if mode == "max" else -1.0

    selected = {}
    for route in sorted({s["route"] for s in runs}):
        cand = [s for s in runs if s["route"] == route]
        # best monitored value; ties -> higher MRR, then smaller learning rate
        best = max(cand, key=lambda s: (sign * s["best_value"], s["best_metrics"].get("val_mrr", 0.0), -s["lr"]))
        selected[route] = {
            "name": best["name"], "lr": best["lr"], "best_epoch": best["best_epoch"],
            "epochs_run": best["epochs_run"], "stop_reason": best["stop_reason"],
            select_by: best["best_value"], "checkpoint_best": best["checkpoint_best"],
            "n_candidates": len(cand),
        }

    out = {"tag": tag, "subject": cfg["subject"], "select_by": select_by, "select_mode": mode,
           "selected": selected, "candidates": [s["name"] for s in runs], "created": now_str(),
           "note": "Chosen on the validation split only; the 200 test conditions were not used."}
    save_json(out, res / f"selected_{tag}.json")

    lines = [f"# Stage 4 runs — tag `{tag}`, {cfg['subject']}", "",
             f"Monitored metric: `{select_by}` ({mode}). ★ = chosen for its route.", "",
             "| | route | lr | best epoch | epochs run | stop | val Top-1 | val Top-5 | val MRR | val median rank "
             "| val cos | train-subset Top-5 | time (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(runs, key=lambda s: (s["route"], s["lr"])):
        m = s["best_metrics"]
        star = "★" if selected[s["route"]]["name"] == s["name"] else ""
        lines.append(f"| {star} | {s['route']} | {s['lr']:g} | {s['best_epoch']} | {s['epochs_run']} | {s['stop_reason']} "
                     f"| {pct(m['val_top1'])} | {pct(m['val_top5'])} | {m['val_mrr']:.4f} | {m['val_median_rank']:.0f} "
                     f"| {m['val_cos']:.3f} | {pct(m['trsub_top5'])} | {s['train_time_s']:.0f} |")
    b = runs[0]["baselines"]
    lines += ["", f"Chance: Top-1 {pct(b['chance_val_top1'])}, MRR {b['chance_val_mrr']:.4f}, "
                  f"median rank {b['chance_val_median_rank']:.0f}.  ",
              f"Predicting the mean training image vector for every sample gives val cos "
              f"{b['mean_predictor_val_cos']:.3f} (MSE {b['mean_predictor_val_mse']:.6f}).", ""]
    (res / f"sweep_{tag}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"[select] -> {res / f'selected_{tag}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
