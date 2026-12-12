"""Thought2Text evaluation: NLG metrics + diagnostics + local Phi-4 and/or OpenAI GPT-4o judge.

Reuses `src/b2l/text_eval.py` (exact Thought2Text BLEU-1/4, ROUGE-1/2/L, METEOR, BERTScore,
`clean_caption_t2t`, and local `microsoft/phi-4` Fluency/Adequacy scoring), and adds:
1. OpenAI GPT-4o API Fluency/Adequacy scorer matching `eval/GPT4_evaluation_of_EEG_results.ipynb`
   with strict row-order preservation, JSON output enforcement, retries, and resumable `.jsonl` caching.
2. Diagnostic statistics (`cls_acc`, `exp_hit`, `pred_hit`, `refuse_rate`, `prompt_leak_rate`).
3. Direct anchor evaluation of the authors' published `eval/predictions.zip`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import time
from typing import Any, Sequence
import zipfile

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..text_eval import (
    PERCENT_METRICS,
    bleu_scores,
    clean_caption_t2t,
    ensure_nltk_data,
    fmt_metric,
    judge_prompt,
    meteor_scores,
    parse_judge,
    rouge_scores,
)
from ..utils import get_logger, git_info, now_str, save_json
from .constants import VARIANT_NAMES, has_prompt_leak, is_refusal, mentions_object

# Exact task wording from `abhijitmishra/Thought2Text/eval/GPT4_evaluation_of_EEG_results.ipynb`
# with an explicit JSON instruction so `response_format={"type": "json_object"}` returns clean scores.
GPT4O_JUDGE_PROMPT = (
    "You are a helpful language evaluator who can evaluate input sentence 2 and provide an evaluation "
    "of its fluency with a Likert scale rating of 1-5, 5 being highly fluent.\n"
    "You will also have to compare two sentences and judge how adequate is input sentence 2 with respect "
    "to input sentence 1, again with a Likert scale rating of 1-5, 5 being highly adequate.\n"
    "Here are the sentences:\n"
    "input_sentence1: {s1}\n"
    "input_sentence2: {s2}\n"
    'Respond with JSON only in the format {{"fluency": <int 1-5>, "adequacy": <int 1-5>}}.'
)


def _call_openai_judge_single(
    client,
    model: str,
    reference: str,
    candidate: str,
    max_retries: int = 5,
    base_delay: float = 1.5,
) -> tuple[float, float, str]:
    prompt = GPT4O_JUDGE_PROMPT.format(s1=reference, s2=candidate)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=40,
            )
            raw = resp.choices[0].message.content or ""
            flu, ade = parse_judge(raw)
            return flu, ade, raw
        except Exception as exc:  # pragma: no cover - network/rate-limit retry path
            last_err = exc
            time.sleep(base_delay * (2**attempt))
    return float("nan"), float("nan"), f"ERROR: {last_err}"


def judge_scores_openai(
    references: Sequence[str],
    candidates: Sequence[str],
    *,
    model: str = "gpt-4o",
    max_workers: int = 8,
    cache_jsonl: Path | None = None,
    client=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `(reference, candidate)` pairs with OpenAI GPT-4o (1-5 Fluency & Adequacy).

    Preserves exact row ordering and caches scored rows in `cache_jsonl` so interrupted
    API runs resume cleanly without re-paying for already scored rows.
    """
    n = len(references)
    cached: dict[int, tuple[float, float]] = {}
    if cache_jsonl and cache_jsonl.exists():
        with open(cache_jsonl, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                cached[int(rec["idx"])] = (float(rec["fluency"]), float(rec["adequacy"]))

    missing = [i for i in range(n) if i not in cached]
    if missing:
        if client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set; required for GPT-4o evaluation.")
            from openai import OpenAI

            client = OpenAI(api_key=api_key)

        if cache_jsonl:
            cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
        cache_f = open(cache_jsonl, "a", encoding="utf-8") if cache_jsonl else None
        try:
            with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
                fut_map = {
                    ex.submit(_call_openai_judge_single, client, model, references[i], candidates[i]): i
                    for i in missing
                }
                for fut in tqdm(as_completed(fut_map), total=len(missing), desc=f"GPT4o({model})", leave=False):
                    idx = fut_map[fut]
                    flu, ade, raw = fut.result()
                    cached[idx] = (flu, ade)
                    if cache_f is not None:
                        cache_f.write(
                            json.dumps(
                                {"idx": idx, "fluency": flu, "adequacy": ade, "raw": raw},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        cache_f.flush()
        finally:
            if cache_f is not None:
                cache_f.close()

    flu_arr = np.array([cached[i][0] for i in range(n)], dtype=np.float64)
    ade_arr = np.array([cached[i][1] for i in range(n)], dtype=np.float64)
    return flu_arr, ade_arr


def judge_scores_local(
    references: Sequence[str],
    candidates: Sequence[str],
    *,
    model_name: str = "microsoft/phi-4",
    dtype_name: str = "bfloat16",
    device: str = "auto",
    batch_size: int = 16,
    max_new_tokens: int = 28,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Local LLM Fluency/Adequacy scorer matching `src/b2l/evaluate_captions.py:part_judge`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..hf_utils import from_pretrained_dtype, pick_device, torch_dtype

    dev = pick_device(device)
    dtype = torch_dtype(dtype_name) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    llm = from_pretrained_dtype(AutoModelForCausalLM, model_name, dtype).to(dev).eval()

    pairs = sorted(set(zip(references, candidates)))
    prompts = [judge_prompt(r, c) for r, c in pairs]
    if getattr(tok, "chat_template", None):
        texts = [
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
    else:
        texts = [p + "\n" for p in prompts]

    order = np.argsort([len(t) for t in texts])
    raw_out = [""] * len(texts)
    with torch.no_grad():
        for start in tqdm(range(0, len(order), batch_size), desc=f"Judge({model_name.split('/')[-1]})", leave=False):
            ii = order[start : start + batch_size]
            enc = tok([texts[int(i)] for i in ii], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            gen = llm.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for i, d in zip(ii, dec):
                raw_out[int(i)] = d.strip()

    rated = {p: (txt, *parse_judge(txt)) for p, txt in zip(pairs, raw_out)}
    vals = [rated[(r, c)] for r, c in zip(references, candidates)]
    del llm
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    flu = np.array([v[1] for v in vals], dtype=np.float64)
    ade = np.array([v[2] for v in vals], dtype=np.float64)
    return flu, ade, [v[0] for v in vals]


def score_prediction_df(
    df: pd.DataFrame,
    *,
    compute_bert: bool = True,
    bert_device: str | None = None,
    bert_batch_size: int = 64,
    judge_mode: str = "none",
    phi4_cfg: dict[str, Any] | None = None,
    openai_model: str = "gpt-4o",
    openai_workers: int = 8,
    cache_dir: Path | None = None,
    system_key: str = "system",
    openai_client=None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Score one Thought2Text prediction DataFrame and return `(summary_metrics, per_row_df)`."""
    ensure_nltk_data()
    refs = [str(x).replace("<s>", "").replace("</s>", "").strip() for x in df["Expected Caption"].fillna("")]
    raw_cands = [str(x) if pd.notna(x) else "" for x in df["Generated Caption"]]
    cands = [clean_caption_t2t(x) for x in raw_cands]

    exp_objs = [str(x) for x in df["Expected object"].fillna("")]
    pred_objs = [str(x) for x in df["Predicted object"].fillna("")]

    b1 = bleu_scores(refs, cands, unigram=True)
    b4 = bleu_scores(refs, cands, unigram=False)
    rg = rouge_scores(refs, cands)
    mt = meteor_scores(refs, cands)

    out_df = pd.DataFrame(
        {
            "expected_object": exp_objs,
            "predicted_object": pred_objs,
            "reference": refs,
            "candidate_raw": raw_cands,
            "candidate": cands,
            "cls_correct": [int(e == p) for e, p in zip(exp_objs, pred_objs)],
            "exp_hit": [int(mentions_object(c, e)) for c, e in zip(raw_cands, exp_objs)],
            "pred_hit": [int(mentions_object(c, p)) for c, p in zip(raw_cands, pred_objs)],
            "refuse": [int(is_refusal(c)) for c in raw_cands],
            "prompt_leak": [int(has_prompt_leak(c)) for c in raw_cands],
            "bleu1": b1,
            "bleu4": b4,
            "rouge1": rg["rouge1"],
            "rouge2": rg["rouge2"],
            "rougeL": rg["rougeL"],
            "meteor": mt,
        }
    )

    if compute_bert:
        from ..text_eval import bertscore_f1

        bdev = bert_device or "cpu"
        f1, _binfo = bertscore_f1(refs, cands, device=bdev)
        out_df["bertscore_f1"] = f1

    jmode = str(judge_mode).lower()
    if jmode in ("phi4", "both"):
        jcfg = phi4_cfg or {}
        flu, ade, _ = judge_scores_local(
            refs,
            cands,
            model_name=str(jcfg.get("model", "microsoft/phi-4")),
            dtype_name=str(jcfg.get("dtype", "bfloat16")),
            device=str(jcfg.get("device", "auto")),
            batch_size=int(jcfg.get("batch_size", 16)),
            max_new_tokens=int(jcfg.get("max_new_tokens", 28)),
        )
        out_df["phi4_fluency"] = flu
        out_df["phi4_adequacy"] = ade

    if jmode in ("gpt4o", "both"):
        cache_p = (cache_dir / f"gpt4o_{system_key}.jsonl") if cache_dir else None
        flu_g, ade_g = judge_scores_openai(
            refs,
            cands,
            model=openai_model,
            max_workers=openai_workers,
            cache_jsonl=cache_p,
            client=openai_client,
        )
        out_df["gpt4o_fluency"] = flu_g
        out_df["gpt4o_adequacy"] = ade_g

    metric_cols = [
        c
        for c in (
            "rouge1",
            "rouge2",
            "rougeL",
            "bleu1",
            "bleu4",
            "meteor",
            "bertscore_f1",
            "phi4_fluency",
            "phi4_adequacy",
            "gpt4o_fluency",
            "gpt4o_adequacy",
            "cls_correct",
            "exp_hit",
            "pred_hit",
            "refuse",
            "prompt_leak",
        )
        if c in out_df.columns
    ]
    summary = {"n": int(len(out_df))}
    for col in metric_cols:
        vals = out_df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        summary[col] = {
            "mean": float(vals.mean()) if len(vals) else float("nan"),
            "sd": float(vals.std()) if len(vals) else float("nan"),
            "n": int(len(vals)),
        }
    return summary, out_df


def _fmt_cell(metrics: dict[str, Any], key: str) -> str:
    if key not in metrics:
        return "–"
    v = metrics[key]["mean"]
    if not np.isfinite(v):
        return "–"
    if key in PERCENT_METRICS or key in ("cls_correct", "exp_hit", "pred_hit", "refuse", "prompt_leak"):
        return f"{v * 100:.1f}"
    if key == "bertscore_f1":
        return f"{v:.3f}"
    return f"{v:.2f}"


def render_comparison_markdown(title: str, rows: list[tuple[str, dict[str, Any]]]) -> str:
    has_phi4 = any("phi4_adequacy" in m for _, m in rows)
    has_gpt4o = any("gpt4o_adequacy" in m for _, m in rows)
    cols = [
        ("ROUGE-1", "rouge1"),
        ("ROUGE-2", "rouge2"),
        ("ROUGE-L", "rougeL"),
        ("BLEU-1", "bleu1"),
        ("BLEU-4", "bleu4"),
        ("METEOR", "meteor"),
        ("BERTScore", "bertscore_f1"),
    ]
    if has_phi4:
        cols += [("Phi4-Flu", "phi4_fluency"), ("Phi4-Ade", "phi4_adequacy")]
    if has_gpt4o:
        cols += [("GPT4o-Flu", "gpt4o_fluency"), ("GPT4o-Ade", "gpt4o_adequacy")]
    cols += [("ClsAcc%", "cls_correct"), ("ExpHit%", "exp_hit"), ("PredHit%", "pred_hit"), ("Refuse%", "refuse"), ("Leak%", "prompt_leak")]

    header = "| System | N | " + " | ".join(h for h, _ in cols) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in cols) + "|"
    lines = [
        f"# {title}",
        "",
        "BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。",
        "",
        header,
        sep,
    ]
    for label, m in rows:
        vals = " | ".join(_fmt_cell(m, k) for _, k in cols)
        lines.append(f"| `{label}` | {m['n']} | {vals} |")
    lines.append("")
    return "\n".join(lines)


def evaluate_infer_directory(
    infer_dir: Path,
    eval_dir: Path,
    *,
    title: str,
    variants: Sequence[str] = VARIANT_NAMES,
    compute_bert: bool = True,
    bert_device: str | None = None,
    judge_mode: str = "none",
    phi4_cfg: dict[str, Any] | None = None,
    openai_model: str = "gpt-4o",
    openai_workers: int = 8,
    openai_client=None,
) -> dict[str, Any]:
    """Evaluate all variant CSVs inside `infer_dir` and write `summary.json`, per-row CSVs, and `comparison.md`."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"t2t_eval_{eval_dir.name}", eval_dir / "eval.log")

    results: dict[str, Any] = {}
    table_rows: list[tuple[str, dict[str, Any]]] = []

    for v in variants:
        csv_p = infer_dir / f"{v}.csv"
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        m, per_df = score_prediction_df(
            df,
            compute_bert=compute_bert,
            bert_device=bert_device,
            judge_mode=judge_mode,
            phi4_cfg=phi4_cfg,
            openai_model=openai_model,
            openai_workers=openai_workers,
            cache_dir=eval_dir / "judge_cache",
            system_key=v,
            openai_client=openai_client,
        )
        per_df.to_csv(eval_dir / f"per_sample_{v}.csv", index=False)
        results[v] = m
        table_rows.append((v, m))
        log.info(
            f"[{v:12s}] R1={fmt_metric('rouge1', m['rouge1']['mean'])} "
            f"B1={fmt_metric('bleu1', m['bleu1']['mean'])} B4={fmt_metric('bleu4', m['bleu4']['mean'])} "
            f"MET={fmt_metric('meteor', m['meteor']['mean'])} "
            f"ExpHit={m['exp_hit']['mean']*100:.1f}% Refuse={m['refuse']['mean']*100:.1f}% "
            f"Leak={m['prompt_leak']['mean']*100:.1f}%"
        )

    md = render_comparison_markdown(title, table_rows)
    (eval_dir / "comparison.md").write_text(md, encoding="utf-8")
    summary = {
        "stage": "t2t_eval",
        "title": title,
        "infer_dir": str(infer_dir),
        "judge_mode": judge_mode,
        "compute_bert": bool(compute_bert),
        "variants": results,
        "git": git_info(),
        "created": now_str(),
    }
    save_json(summary, eval_dir / "summary.json")
    return summary


def evaluate_author_predictions_zip(
    zip_path: str | Path,
    eval_dir: Path,
    *,
    llms: Sequence[str] = ("Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen2.5-7B-Instruct"),
    compute_bert: bool = True,
    bert_device: str | None = None,
    judge_mode: str = "none",
    phi4_cfg: dict[str, Any] | None = None,
    openai_model: str = "gpt-4o",
    openai_workers: int = 8,
    openai_client=None,
) -> dict[str, Any]:
    """Score the authors' official `eval/predictions.zip` with the exact same pipeline as an anchor."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    mapping = [
        ("ONLY_OBJ", "chance1"),
        ("OBJ+RAND_EMB", "chance2"),
        ("ONLY_EEG", "only_eeg"),
        ("NO_STAGE2", "no_stage2_all"),
        ("ALL", "all"),
    ]
    all_summary: dict[str, Any] = {}
    table_rows: list[tuple[str, dict[str, Any]]] = []

    with zipfile.ZipFile(zip_path) as zf:
        for llm_name in llms:
            for paper_name, suffix in mapping:
                member = f"results/results_{llm_name}_{suffix}.csv"
                if member not in zf.namelist():
                    continue
                with zf.open(member) as f:
                    df = pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"))
                key = f"{llm_name}:{paper_name}"
                m, per_df = score_prediction_df(
                    df,
                    compute_bert=compute_bert,
                    bert_device=bert_device,
                    judge_mode=judge_mode,
                    phi4_cfg=phi4_cfg,
                    openai_model=openai_model,
                    openai_workers=openai_workers,
                    cache_dir=eval_dir / "judge_cache",
                    system_key=key.replace(":", "_"),
                    openai_client=openai_client,
                )
                per_df.to_csv(eval_dir / f"author_{llm_name}_{paper_name}.csv", index=False)
                all_summary[key] = m
                table_rows.append((key, m))

    md = render_comparison_markdown("Thought2Text Author `predictions.zip` Anchor Re-Evaluation", table_rows)
    (eval_dir / "comparison.md").write_text(md, encoding="utf-8")
    summary = {
        "stage": "t2t_eval_author_zip",
        "zip_path": str(zip_path),
        "judge_mode": judge_mode,
        "compute_bert": bool(compute_bert),
        "systems": all_summary,
        "git": git_info(),
        "created": now_str(),
    }
    save_json(summary, eval_dir / "summary.json")
    return summary
