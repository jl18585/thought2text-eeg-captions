#!/usr/bin/env python
"""Compact result tables of protocol b2t_v2 for the technical report, built ONLY from the result files in
results/ (after `collect`). Nothing is typed by hand: a table exists only if its result files exist.

    python scripts/b2t_report_tables.py            # prints the blocks
    python scripts/b2t_report_tables.py --write    # also replaces the marked blocks in report/technical_report.md

Blocks in the report are delimited by  <!-- BEGIN b2t:<name> -->  and  <!-- END b2t:<name> -->.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from b2l.protocol import comparisons_for, load_protocol  # noqa: E402

COLS = [("rouge1", "ROUGE-1", 100, 1), ("bleu4", "BLEU-4", 100, 1), ("meteor", "METEOR", 100, 1), ("bertscore_f1", "BERTScore", 1, 3),
        ("fluency", "流畅度", 1, 2), ("adequacy", "充分性", 1, 2), ("clipscore", "CLIPScore", 1, 2), ("cap2img_top5", "Cap2Img@5", 100, 1),
        ("obj_named", "说对物体 %", 100, 1)]
PAIR_COLS = ["rouge1", "meteor", "adequacy", "clipscore", "cap2img_top5", "obj_named", "ref_nll"]
PAIR_NAMES = {"rouge1": "ROUGE-1", "meteor": "METEOR", "adequacy": "充分性", "clipscore": "CLIPScore", "cap2img_top5": "Cap2Img@5",
              "obj_named": "说对物体", "ref_nll": "参考描述 NLL"}
SCALE = {"rouge1": 100, "meteor": 100, "cap2img_top5": 100, "obj_named": 100}


def _rows(tag: str) -> list[dict]:
    f = ROOT / "results" / "b2t" / "sub-01" / tag / "eval" / "summary.csv"
    return list(csv.DictReader(open(f))) if f.exists() else []


def _fmt(v: str, scale: float, prec: int) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "–"
    return "–" if x != x else f"{scale * x:.{prec}f}"


def table(rows: list[dict], picks: list[tuple[str, str, str]], extra: tuple[str, ...] = ("n_unique_captions",)) -> str:
    """picks: (experiment, system, row label)."""
    by = {(r["experiment"], r["system"]): r for r in rows}
    head = "| 设置 | 实验 / 描述组 | " + " | ".join(c[1] for c in COLS) + (" | 不同描述数 |" if extra else " |")
    L = [head, "|---|---|" + "---|" * (len(COLS) + (1 if extra else 0))]
    for e, s, label in picks:
        r = by.get((e, s))
        if r is None:
            L.append(f"| {label} | `{e}` / `{s}` | " + " | ".join("**未运行**" if i == 0 else "" for i in range(len(COLS))) + (" | |" if extra else " |"))
            continue
        L.append(f"| {label} | `{e}` / `{s}` | " + " | ".join(_fmt(r[c[0]], c[2], c[3]) for c in COLS) + (f" | {r['n_unique_captions']} |" if extra else " |"))
    return "\n".join(L)


def pairs(tag: str, group: str, P: dict, name_filter) -> str:
    f = ROOT / "results" / "b2t" / "sub-01" / tag / "eval" / "summary.json"
    done = json.loads(f.read_text())["comparisons"] if f.exists() else {}
    L = ["| 比较（A − B，同一批 200 个测试条件，1 万次配对 bootstrap，95% 区间；\\* = 区间不含 0） | " + " | ".join(PAIR_NAMES[m] for m in PAIR_COLS) + " |",
         "|---|" + "---|" * len(PAIR_COLS)]
    for c in comparisons_for(P, group):
        if not name_filter(c):
            continue
        label = f"{c['a']['experiment']} `{c['a']['system']}` − {c['b']['experiment']} `{c['b']['system']}`"
        st = done.get(c["name"])
        if st is None:
            L.append(f"| {label} | " + " | ".join(["**未运行**"] + [""] * (len(PAIR_COLS) - 1)) + " |")
            continue
        cells = []
        for m in PAIR_COLS:
            s = st.get(m)
            if not s or not s.get("n"):
                cells.append("–")
                continue
            k = SCALE.get(m, 1)
            p = 1 if k == 100 else 2
            cells.append(f"{k * s['diff']:+.{p}f} [{k * s['ci95'][0]:+.{p}f}, {k * s['ci95'][1]:+.{p}f}]" + (" \\*" if s["ci_excludes_zero"] else ""))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def stratified(tag: str, exp: str, systems: list[str]) -> str:
    f = ROOT / "results" / "b2t" / "sub-01" / tag / "eval" / "per_caption.csv"
    if not f.exists():
        return "**未运行**"
    import pandas as pd
    d = pd.read_csv(f, keep_default_na=False, na_values=[""])
    d = d[d["experiment"] == exp]
    L = ["| 描述组 | 预测标签 | 样本数 | ROUGE-1 | 充分性 | CLIPScore | Cap2Img@5 | 说对物体 % |", "|---|---|---|---|---|---|---|---|"]
    for s in systems:
        g = d[d["system"] == s]
        for ok, name in ((1, "对"), (0, "错")):
            h = g[g["label_correct"].astype(float) == ok]
            if not len(h):
                continue
            L.append(f"| `{s}` | {name} | {len(h)} | {100 * h['rouge1'].mean():.1f} | {h['adequacy'].mean():.2f} | {h['clipscore'].mean():.2f} | "
                     f"{100 * h['cap2img_top5'].mean():.1f} | {100 * h['obj_named'].mean():.1f} |")
    return "\n".join(L)


def run_facts(tag: str, exps: list[str]) -> str:
    L = ["| 实验 | 训练结束 | 步数 | 选中检查点的验证损失（推理提示词）| 打乱向量 | 均值向量 | 真标签 | 标签正确率：验证 / 训练图库 / 测试 | 测试生成：有无缓存前 8 句相同 | 运行时的提交 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for e in exps:
        d = ROOT / "results" / "b2t" / "sub-01" / tag / e
        if not (d / "summary.json").exists():
            L.append(f"| `{e}` | **未运行** | | | | | | | | |")
            continue
        s = json.loads((d / "summary.json").read_text())
        g = json.loads((d / "generation.json").read_text()) if (d / "generation.json").exists() else {}
        b, lab, gl = s["best_metrics"], s.get("labels") or {}, g.get("labels") or {}
        f3 = lambda k: f"{b[k]:.3f}" if k in b else "–"                                  # noqa: E731
        acc = (f"{100 * lab['val_label_accuracy']:.1f}% / {100 * lab['train_label_accuracy']:.1f}%" if lab else "– / –") + \
              (f" / {100 * gl['n_correct'] / g['n']:.1f}%" if gl else " / –")
        chk = (g.get("decoding") or {}).get("cache_check") or {}
        L.append(f"| `{e}` | {s['stop_reason']} | {s['steps_run']} | {f3('val_loss')} | {f3('val_loss_shuffled_vec')} | {f3('val_loss_meanvec')} | "
                 f"{f3('val_loss_true_label')} | {acc} | {chk.get('identical_captions', '–')} / {chk.get('n', '–')} | `{s['git']['commit'][:7]}` |")
    return "\n".join(L)


def retrieval() -> str:
    L = []
    sw = ROOT / "results" / "stage4" / "sub-01" / "sweep_b2t_v2_final.md"
    if not sw.exists():
        return "**未运行**"
    L += ["验证集（740 张、74 个未见概念；选模只看这一列的 Top-5），`results/stage4/sub-01/sweep_b2t_v2_final.md`：", ""]
    L += [ln for ln in sw.read_text().splitlines() if ln.startswith("|")]
    for tag in ("b2t_v2_k1", "b2t_v2_k16"):
        f = ROOT / "results" / "b2t" / "sub-01" / tag / "eval" / "retrieval_geometry.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(open(f)))
        L += ["", f"测试集（统一协议：候选 = 200 张测试图片自身的特征；`results/b2t/sub-01/{tag}/eval/retrieval_geometry.csv`）：", "",
              "| 向量缓存 | Top-1 | Top-5 | MRR | 中位名次 | CSLS Top-1 | CSLS Top-5 | 与自己图片的余弦 | EEG 向量两两余弦 | 均值向量预测的余弦 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| `{r['cache']}` | {100 * float(r['top1']):.1f}% | {100 * float(r['top5']):.1f}% | {float(r['mrr']):.3f} | {float(r['median_rank']):.0f} | "
                     f"{100 * float(r['csls_top1']):.1f}% | {100 * float(r['csls_top5']):.1f}% | {float(r['cos_true']):.3f} | {float(r['pair_cos_eeg']):.3f} | "
                     f"{float(r['mean_predictor_cos_true']):.3f} |")
        break
    return "\n".join(L)


def blocks() -> dict[str, str]:
    P = load_protocol()
    out = {"retrieval": retrieval()}
    for part, group in (("A", "k1"), ("B", "k1"), ("C", "k16")):
        tag = P["groups"][group]["tag"]
        rows = _rows(tag)
        lab = [("all_final", "ALL", "ALL"), ("all_final", "ONLY_OBJ", "ONLY_OBJ"), ("all_final", "ONLY_EEG", "ONLY_EEG"),
               ("all_final", "OBJ+RAND_EMB", "OBJ+RAND_EMB"), ("all_final_nostage2", "ALL", "NO_STAGE2（带标签，另训）")]
        ctl = [("all_final", "ALL:shuffled_vec_fixed_label", "固定预测标签，只打乱 EEG 向量"), ("all_final", "ALL:shuffled_joint", "向量与标签一起换成别的样本"),
               ("all_final", "ALL:constant_mean_fixed_label", "固定预测标签，常量均值向量"), ("all_final", "ref:oracle_label", "参考：真标签（不是 EEG 结果）"),
               ("all_final", "ref:image_feature", "参考：真图特征 + 预测标签（不是 EEG 结果）"),
               ("img_final_label", "ref:image_feature", "参考：图片 Adapter + 真图特征 + 预测标签"),
               ("anchor", "anchor:reference_shuffled", "锚点：别的图片的参考描述")]
        nol = [("eeg_final", "eeg:real", "真实 EEG"), ("eeg_final", "eeg:shuffled_vec", "打乱 EEG"), ("eeg_final", "eeg:constant_mean", "常量均值"),
               ("eeg_final", "ref:image_feature", "参考：真图特征（不是 EEG 结果）"), ("eeg_final_nostage2", "eeg:real", "NO_STAGE2（无标签，另训）"),
               ("img_final", "ref:image_feature", "参考：图片 Adapter + 真图特征"), ("img_final", "ref:image_constant", "参考：图片 Adapter + 常量向量"),
               ("anchor", "anchor:reference_shuffled", "锚点：别的图片的参考描述")]
        is_lab = lambda c: all(c[s]["experiment"] in ("all_final", "all_final_nostage2", "img_final_label", "all_final_t2tloss") for s in "ab")  # noqa: E731
        if part in ("A", "C"):
            p = part if part == "A" else "C_label"
            out[f"{p}_main"] = table(rows, lab)
            out[f"{p}_controls"] = table(rows, ctl)
            out[f"{p}_strat"] = stratified(tag, "all_final", ["ALL", "ONLY_OBJ", "ONLY_EEG", "OBJ+RAND_EMB", "ALL:shuffled_vec_fixed_label", "ref:oracle_label"])
            out[f"{p}_pairs"] = pairs(tag, group, P, lambda c: is_lab(c) and "t2tloss" not in c["a"]["experiment"])
            out[f"{p}_runs"] = run_facts(tag, ["img_final_label", "all_final", "all_final_nostage2"])
        if part in ("B", "C"):
            p = part if part == "B" else "C_plain"
            out[f"{p}_main"] = table(rows, nol)
            out[f"{p}_pairs"] = pairs(tag, group, P, lambda c: not is_lab(c) and all(c[s]["experiment"] in ("eeg_final", "eeg_final_nostage2", "img_final", "all_final") for s in "ab"))
            out[f"{p}_runs"] = run_facts(tag, ["img_final", "eeg_final", "eeg_final_nostage2"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--report", default="report/technical_report.md")
    a = ap.parse_args()
    B = blocks()
    if not a.write:
        for k, v in B.items():
            print(f"\n<!-- {k} -->\n{v}")
        return 0
    p = ROOT / a.report
    s = p.read_text()
    missing = []
    for k, v in B.items():
        pat = re.compile(rf"(<!-- BEGIN b2t:{re.escape(k)} -->\n)(?:.*?\n)??(<!-- END b2t:{re.escape(k)} -->)", re.S)
        if not pat.search(s):
            missing.append(k)
            continue
        s = pat.sub(lambda m: m.group(1) + v + "\n" + m.group(2), s)
    p.write_text(s)
    print(f"[report-tables] {len(B) - len(missing)} blocks written to {a.report}" + (f"; no marker for: {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
