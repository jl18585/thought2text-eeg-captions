#!/usr/bin/env python
"""Brain-to-Text protocol b2t_v2: one entry point for the steps that follow the alignment training.

Groups (protocol file): k1 = paper-method comparison (1 soft token), k16 = engineering extension (16 soft tokens).

    python scripts/b2t.py check                               # protocol vs repository (CPU, no data needed)
    python scripts/b2t.py manifest --write                    # docs/experiment_manifest.md with run status
    python scripts/b2t.py smoke                               # synthetic end-to-end run of both groups with a toy LLM (CPU, a few minutes)
    python scripts/b2t.py rescore-legacy                      # earlier per-caption results in the unified tables (CPU)
    python scripts/b2t.py vectors --name nice_final --selected b2t_v2_final --route contrastive
    python scripts/b2t.py select-layer                        # picks l10 / l14 on validation, exports nice_mid
    python scripts/b2t.py caption --group k1 --config configs/b2t/all_final.yaml [--parts train generate refnll] [--force]
    python scripts/b2t.py eval --group k1 [--parts retrieval metrics clip judge report]
    python scripts/b2t.py trace --group k1 --experiment all_final --sample-id 0
    python scripts/b2t.py budget                              # GPU budget table from the measured smoke run

On the cluster these are wrapped by scripts/run_on_node.sh (steps b2t_*), which adds logs and a STATUS file.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config, repo_path  # noqa: E402
from b2l.protocol import (DEFAULT_PROTOCOL, assert_in_group, check_protocol, comparisons_for, experiment_status, group_overrides,  # noqa: E402
                          load_protocol, manifest_markdown)


def _grouped(a):
    """Config of a run: the group (tag, soft-token count) from the protocol first, then any explicit --set."""
    P = load_protocol(a.protocol)
    return load_config(a.config, group_overrides(P, a.group) + list(a.set)), P


def cmd_check(a) -> int:
    res = check_protocol(load_protocol(a.protocol))
    for status, msg in res:
        if status == "FAIL" or a.verbose:
            print(f"{status}  {msg}")
    n_fail = sum(s == "FAIL" for s, _ in res)
    print(f"[check] {len(res) - n_fail} passed, {n_fail} failed")
    return 1 if n_fail else 0


def cmd_manifest(a) -> int:
    P = load_protocol(a.protocol)
    md = manifest_markdown(P, experiment_status(P, a.results_root))
    if a.write:
        repo_path("docs/experiment_manifest.md").write_text(md)
        print("[manifest] -> docs/experiment_manifest.md")
    else:
        print(md)
    return 0


def _stage4_checkpoint(cfg: dict, tag: str, route: str) -> str:
    f = Path(cfg["experiment"]["output_root"]) / "results" / "stage4" / cfg["subject"] / f"selected_{tag}.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing — run the alignment training and scripts/stage4_select.py --tag {tag} first")
    return json.loads(f.read_text())["selected"][route]["checkpoint_best"]


def cmd_vectors(a) -> int:
    from b2l.b2t_run import run_vectors
    cfg = load_config(a.config, a.set)
    ckpt = a.checkpoint or _stage4_checkpoint(cfg, a.selected, a.route)
    return run_vectors(cfg, a.name, ckpt, a.force)


def cmd_select_layer(a) -> int:
    """Validation-only choice of the intermediate layer (protocol: alignment.layer_selection)."""
    from b2l.b2t_run import run_vectors
    from b2l.utils import now_str, save_json
    cfg, P = load_config(a.config, a.set), load_protocol(a.protocol)
    s4 = Path(cfg["experiment"]["output_root"]) / "results" / "stage4" / cfg["subject"]
    cand = {}
    for key in ("final", "l10", "l14"):
        f = s4 / f"selected_{P['alignment']['targets'][key]['tag']}.json"
        if not f.exists():
            print(f"[select-layer] {f} missing")
            return 1
        sel = json.loads(f.read_text())["selected"]["contrastive"]
        m = json.loads((s4 / sel["name"] / "summary.json").read_text())["best_metrics"]
        cand[key] = {"tag": P["alignment"]["targets"][key]["tag"], "name": sel["name"], "checkpoint_best": sel["checkpoint_best"],
                     "val_top1": m["val_top1"], "val_top5": m["val_top5"], "val_mrr": m["val_mrr"], "val_cos": m["val_cos"]}
    mid = max(("l10", "l14"), key=lambda k: (cand[k]["val_top5"], cand[k]["val_mrr"]))
    out = Path(cfg["experiment"]["output_root"]) / "results" / "b2t" / cfg["subject"] / "alignment"
    save_json({"rule": P["alignment"]["layer_selection"], "candidates": cand, "mid": mid, "test_split_used": False,
               "note": "validation retrieval is 740-way in each layer's own feature space with the same candidate pictures; "
                       "cosine values of different spaces are not compared", "created": now_str()}, out / "layer_selection.json")
    for k, v in cand.items():
        print(f"[select-layer] {k}: val Top-1 {100 * v['val_top1']:.1f}% Top-5 {100 * v['val_top5']:.1f}% MRR {v['val_mrr']:.3f}")
    print(f"[select-layer] mid = {mid}")
    return run_vectors(cfg, "nice_mid", cand[mid]["checkpoint_best"], a.force)


def cmd_caption(a) -> int:
    from b2l.b2t_run import run_caption
    cfg, P = _grouped(a)
    g = P["groups"][a.group]
    if int(cfg["b2t"]["adapter"]["n_soft_tokens"]) != int(g["n_soft_tokens"]):
        raise SystemExit(f"group {a.group} fixes {g['n_soft_tokens']} soft token(s); --set may not change it")
    if not a.any_tag:                                           # smoke / timing runs use their own tag and skip these checks
        assert_in_group(P, cfg["b2t"]["experiment"], a.group)
        if cfg["b2t"]["tag"] != g["tag"]:
            raise SystemExit(f"group {a.group} writes to tag {g['tag']}; use --any-tag for smoke or timing runs")
    return run_caption(cfg, a.parts, a.force)


def cmd_decode_check(a) -> int:
    from b2l.b2t_run import run_decode_check
    return run_decode_check(_grouped(a)[0], a.n)


def cmd_eval(a) -> int:
    from b2l.b2t_run import run_eval
    cfg, P = _grouped(a)
    return run_eval(cfg, a.parts, comparisons_for(P, a.group))


def cmd_rescore_legacy(a) -> int:
    from b2l.legacy_rescore import run_rescore
    return run_rescore(a.out, a.n_boot)


def cmd_smoke(a) -> int:
    from b2l.b2t_smoke import run_smoke
    return run_smoke(a.keep)


def cmd_budget(a) -> int:
    from b2l.budget import budget_markdown
    cfg = load_config(a.config, a.set)
    root = a.results_root or str(Path(cfg["experiment"]["output_root"]) / "results")
    md = budget_markdown(load_protocol(a.protocol), root, cfg["subject"], a.tag)
    out = Path(root) / "b2t" / cfg["subject"] / f"budget_{a.tag}.md"
    if out.parent.exists():
        out.write_text(md)
    print(md)
    return 0


def cmd_trace(a) -> int:
    from b2l.b2t_trace import run_trace
    return run_trace(_grouped(a)[0], a.experiment, a.sample_id, a.results_root)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=DEFAULT_PROTOCOL)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, config="configs/b2t/base.yaml"):
        p.add_argument("--config", default=config)
        p.add_argument("--set", nargs="*", default=[])

    p = sub.add_parser("check"); p.add_argument("-v", "--verbose", action="store_true"); p.set_defaults(fn=cmd_check)
    p = sub.add_parser("manifest"); p.add_argument("--write", action="store_true"); p.add_argument("--results-root", default="results")
    p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("vectors"); common(p, "configs/b2t/align.yaml"); p.add_argument("--name", required=True)
    p.add_argument("--checkpoint"); p.add_argument("--selected", help="stage-4 tag: use the checkpoint chosen in selected_<tag>.json")
    p.add_argument("--route", default="contrastive"); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_vectors)
    p = sub.add_parser("select-layer"); common(p, "configs/b2t/align.yaml")
    p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_select_layer)
    group = dict(required=True, choices=["k1", "k16"], help="k1 = paper-method comparison (1 soft token); k16 = engineering extension")
    p = sub.add_parser("caption"); common(p); p.add_argument("--group", **group)
    p.add_argument("--parts", nargs="*", choices=["train", "generate", "refnll"]); p.add_argument("--force", action="store_true")
    p.add_argument("--any-tag", action="store_true", help="allow a tag other than the group's (smoke and timing runs)")
    p.set_defaults(fn=cmd_caption)
    p = sub.add_parser("decode-check"); common(p); p.add_argument("--group", **group); p.add_argument("--n", type=int, default=16)
    p.set_defaults(fn=cmd_decode_check)
    p = sub.add_parser("eval"); common(p); p.add_argument("--group", **group)
    p.add_argument("--parts", nargs="*", choices=["retrieval", "metrics", "clip", "judge", "report"]); p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("rescore-legacy"); p.add_argument("--out", default="results/unified/legacy"); p.add_argument("--n-boot", type=int, default=10000)
    p.set_defaults(fn=cmd_rescore_legacy)
    p = sub.add_parser("smoke"); p.add_argument("--keep", help="keep the temporary run directory here"); p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("budget"); common(p); p.add_argument("--tag", default="b2t_gpusmoke"); p.add_argument("--results-root", default=None)
    p.set_defaults(fn=cmd_budget)
    p = sub.add_parser("trace"); common(p); p.add_argument("--group", **group); p.add_argument("--experiment", required=True); p.add_argument("--sample-id", type=int, default=0)
    p.add_argument("--results-root", default=None); p.set_defaults(fn=cmd_trace)
    a = ap.parse_args()
    if a.cmd == "vectors" and not (a.checkpoint or a.selected):
        ap.error("vectors needs --checkpoint or --selected")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
