"""GPU budget from a measured smoke run (scripts/run_on_node.sh b2t_gpu_smoke).

Reads the timing fields that the smoke run wrote (seconds per optimizer step, seconds per evaluation, captions
per second, peak memory) and extrapolates to the jobs of the protocol. Every number in the table is either
measured in the smoke run or an extrapolation that says so; nothing is taken from earlier plans.
"""
from __future__ import annotations

import json
from pathlib import Path

from .caption_systems import image_plan, system_plan
from .protocol import _cfg


def budget_markdown(P: dict, results_root: str | Path, subject: str, smoke_tag: str = "b2t_gpusmoke") -> str:
    root = Path(results_root) / "b2t" / subject
    meas = {}
    for d in sorted(p for p in root.glob(f"{smoke_tag}*/*") if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        if "n_soft_tokens" not in s:                                  # e.g. an eval folder
            continue
        v = json.loads((d / "val_generation.json").read_text()) if (d / "val_generation.json").exists() else {}
        meas[f"{d.parent.name}/{d.name}"] = {
            "label": bool(s.get("use_label")), "k": s.get("n_soft_tokens"), "s_step": s.get("seconds_per_step_train_only"),
            "s_eval": s.get("eval_seconds_mean"), "steps": s.get("steps_run"), "spe": s.get("steps_per_epoch"),
            "epochs": s.get("max_epochs"), "mem": s.get("peak_gpu_mem_gb"), "cps": v.get("captions_per_second"),
            "mem_gen": v.get("peak_gpu_mem_gb"), "stops": v.get("stop_reasons") or {}, "chk": v.get("cache_check") or {},
            "ntok": v.get("tokens_generated_min_mean_max"), "input": (s.get("inputs") or {}).get("input")}
    if not meas:
        return f"No smoke measurements under {root}/{smoke_tag}*. Run `bash scripts/run_on_node.sh b2t_gpu_smoke` in a GPU session first.\n"
    L = [f"# GPU budget from the smoke run `{smoke_tag}`", "", "## Measured", "",
         "| smoke experiment | label in prompt | soft tokens | s / optimizer step | s / evaluation | captions / s | peak GPU memory (train / generate) |",
         "|---|---|---|---|---|---|---|"]
    for n, m in meas.items():
        L.append(f"| {n} | {m['label']} | {m['k']} | {m['s_step']} | {m['s_eval']} | {m['cps']} | {m['mem']} / {m['mem_gen']} GB |")
    L += ["", "## Decoding on validation data (no test data read)", "",
          "| smoke experiment | input | validation captions ended by the end token / at the length limit | generated tokens (min / mean / max) | "
          "cached vs uncached decoding: identical captions | prompt lengths in that check (tokens, min-max) |", "|---|---|---|---|---|---|"]
    for n, m in meas.items():
        c = m["chk"]
        L.append(f"| {n} | {m['input']} | {m['stops'].get('end_token', '-')} / {m['stops'].get('length_limit', '-')} | "
                 f"{' / '.join(str(x) for x in (m['ntok'] or ['-']))} | {c.get('identical_captions', '-')} of {c.get('n', '-')} | "
                 f"{'-'.join(str(x) for x in c.get('prompt_tokens_min_max', ['-']))} |")
    L += ["", "## Extrapolated to the protocol's jobs", "",
          "Training time = steps x (s/step) + evaluations x (s/evaluation), at the maximum number of epochs (early stopping can "
          "only shorten it). Generation = captions / (captions per second). Model loading and the evaluation stage are not included.", "",
          "| group / experiment | trains | training (min, upper bound) | validation captions (min) | test captions (min) | depends on |", "|---|---|---|---|---|---|"]
    from .protocol import group_overrides
    tot = 0.0
    for gname in P["groups"]:
      for e in P["experiments"]:
        if "config" not in e or gname not in e["groups"]:
            continue
        c = _cfg(e["config"], group_overrides(P, gname))
        b = c["b2t"]
        lab, k = bool(b["labels"]["enabled"]), int(b["adapter"]["n_soft_tokens"])
        m = next((v for v in meas.values() if v["label"] == lab and v["k"] == k), None)
        if m is None:
            L.append(f"| {gname} / {e['id']} | – | no smoke measurement for label={lab}, k={k} | | | |")
            continue
        plan = image_plan(lab) if b["vectors"]["input"] == "image" else system_plan(lab, True, lab)
        n_test = 200 * len(plan)
        n_val = 2 * int(b["generate"].get("val_limit") or 740)
        train_min = 0.0
        if b["adapter"].get("train_enabled", True) and m["s_step"] and m["spe"]:
            steps = int(b["train"]["epochs"]) * int(m["spe"])
            train_min = (steps * m["s_step"] + (steps // int(b["train"]["eval_every_steps"]) + 1) * (m["s_eval"] or 0)) / 60
        cps = m["cps"] or float("nan")
        val_min, test_min = n_val / cps / 60, n_test / cps / 60
        tot += train_min + val_min + test_min
        L.append(f"| {gname} / {e['id']} | {'yes' if train_min else 'no'} | {train_min:.0f} | {val_min:.1f} | {test_min:.1f} | {', '.join(e.get('needs', []))} |")
    L += ["", f"Sum over all caption experiments: about {tot / 60:.1f} GPU hours (extrapolated; excludes model loading, alignment "
          "training and evaluation).", ""]
    return "\n".join(L)
