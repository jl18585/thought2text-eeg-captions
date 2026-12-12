"""Stage 8: evaluate the captions generated from test EEG (stage 7), following Thought2Text.

Parts (each writes its own file, so a part can be rerun on its own):
    metrics    BLEU-1/4, ROUGE-1/2/L, METEOR, BERTScore against the reference caption   -> text_metrics.csv
    clipscore  CLIPScore of every caption against the picture the subject saw           -> clipscore.csv
    judge      fluency and adequacy (1-5) rated by a local LLM                          -> judge.csv
    report     merge, tables, paired statistics, combined report                        -> per_caption.csv,
               metrics_table.md, paired_stats.md, final_report.md, summary.json

Caption sets ("systems"), 200 captions each: for every route the captions from the real EEG, from shuffled EEG
and one constant caption (what the route writes for the average EEG vector); two anchors — the reference of
another picture (fluent but unrelated) and the reference itself (maximum of every measure).

Nothing is generated or trained here; the captions are the fixed ones from stage 7.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .caption_utils import mentions_concept
from .data.captions import caption_paths, load_captions_checked
from .text_eval import (JUDGE_METRICS, JUDGE_PROMPT, T2T_SOURCE, TEXT_METRICS, build_systems, clean_caption_t2t,
                        fmt_metric, judge_prompt, package_versions, paired_difference, parse_judge, summarise)
from .utils import get_logger, git_info, now_str, save_json, sha256_file

ALL_METRICS = TEXT_METRICS + JUDGE_METRICS + ["clipscore"]


# ----------------------------------------------------------------------------------------------------------
# parts
# ----------------------------------------------------------------------------------------------------------
def part_metrics(base: pd.DataFrame, E: dict, device: str, log) -> tuple[pd.DataFrame, dict]:
    from .text_eval import bertscore_f1, bleu_scores, ensure_nltk_data, meteor_scores, rouge_scores

    refs, cands = base["reference"].tolist(), base["candidate"].tolist()
    info = {"nltk_data": ensure_nltk_data(), "source": T2T_SOURCE}
    out = base[["system", "cond_idx"]].copy()
    t0 = time.time()
    out["bleu1"] = bleu_scores(refs, cands, unigram=True)
    out["bleu4"] = bleu_scores(refs, cands)
    for k, v in rouge_scores(refs, cands).items():
        out[k] = v
    out["meteor"] = meteor_scores(refs, cands)
    log.info(f"BLEU / ROUGE / METEOR for {len(out)} captions in {time.time() - t0:.0f}s")
    if E.get("bertscore", {}).get("enabled", True):
        t0 = time.time()
        f1, binfo = bertscore_f1(refs, cands, device)
        out["bertscore_f1"] = f1
        info["bertscore"] = binfo
        log.info(f"BERTScore in {time.time() - t0:.0f}s ({binfo['implementation']})")
    return out, info


def part_clipscore(base: pd.DataFrame, cfg: dict, man: pd.DataFrame, E: dict, device: str, log) -> tuple[pd.DataFrame, dict]:
    """CLIPScore (Hessel et al. 2021): w * max(cos(caption, image), 0), w = 2.5, with the stage-3 image features."""
    import torch
    from transformers import CLIPModel, CLIPTokenizer

    from .data.datasets import load_features_checked

    C = E["clipscore"]
    img = load_features_checked(cfg, "test", man).astype(np.float32)          # row i = picture of test condition i
    img = img / np.linalg.norm(img, axis=1, keepdims=True)
    model = CLIPModel.from_pretrained(C["model_name"]).to(device).eval()
    tk = CLIPTokenizer.from_pretrained(C["model_name"])
    texts = sorted(set(base["candidate_raw"]))
    feats = {}
    bs = int(C.get("batch_size", 128))
    with torch.no_grad():
        for s in range(0, len(texts), bs):
            enc = tk(texts[s: s + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            pooled = model.text_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).pooler_output
            f = torch.nn.functional.normalize(model.text_projection(pooled).float(), dim=-1).cpu().numpy()
            feats.update(dict(zip(texts[s: s + bs], f)))
    w = float(C.get("weight", 2.5))
    row = {int(c): i for i, c in enumerate(man["cond_idx"])}
    cos = np.array([float(feats[t] @ img[row[int(c)]]) for t, c in zip(base["candidate_raw"], base["cond_idx"])])
    out = base[["system", "cond_idx"]].copy()
    out["clip_cos"] = cos
    out["clipscore"] = w * np.clip(cos, 0, None)
    log.info(f"CLIPScore for {len(out)} captions ({len(texts)} distinct texts)")
    return out, {"model": C["model_name"], "weight": w, "image_features": cfg["features"]["name"],
                 "definition": "w * max(cos(text embedding, image embedding), 0), no reference used"}


def part_judge(base: pd.DataFrame, E: dict, log) -> tuple[pd.DataFrame, dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype

    J = E["judge"]
    dev = pick_device(J.get("device", "auto"))
    dtype = torch_dtype(J["dtype"]) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(J["model_name"])
    tok.padding_side = "left"                                             # batched generation
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    llm = from_pretrained_dtype(AutoModelForCausalLM, J["model_name"], dtype).to(dev).eval()
    log.info(f"judge {J['model_name']} loaded in {time.time() - t0:.0f}s on {dev} ({dtype})")

    pairs = sorted(set(zip(base["reference"], base["candidate_raw"])))    # identical pairs are rated once
    prompts = [judge_prompt(r, c) for r, c in pairs]
    if getattr(tok, "chat_template", None):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts]
    else:
        texts = [p + "\n" for p in prompts]
    order = np.argsort([len(t) for t in texts])                           # similar lengths together: little padding
    raw = [""] * len(texts)
    bs, max_new = int(J.get("batch_size", 16)), int(J.get("max_new_tokens", 24))
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), bs):
            ii = order[s: s + bs]
            enc = tok([texts[i] for i in ii], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            out = llm.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, d in zip(ii, dec):
                raw[int(i)] = d.strip()
            if (s // bs) % 20 == 0:
                log.info(f"judge {min(s + bs, len(order))}/{len(order)} | {raw[int(ii[0])]!r}")
    seconds = time.time() - t0
    rated = {p: (r, *parse_judge(r)) for p, r in zip(pairs, raw)}
    out = base[["system", "cond_idx"]].copy()
    vals = [rated[(r, c)] for r, c in zip(base["reference"], base["candidate_raw"])]
    out["judge_raw"] = [v[0] for v in vals]
    out["fluency"] = [v[1] for v in vals]
    out["adequacy"] = [v[2] for v in vals]
    n_bad = int(out[["fluency", "adequacy"]].isna().any(axis=1).sum())
    log.info(f"judge: {len(pairs)} distinct pairs rated in {seconds:.0f}s; {n_bad} of {len(out)} rows could not be parsed")
    del llm
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, {"model": J["model_name"], "dtype": str(dtype), "decoding": f"greedy, max_new_tokens {max_new}",
                 "prompt": JUDGE_PROMPT, "sentence_1": "reference caption", "sentence_2": "caption being rated",
                 "n_pairs": len(pairs), "n_rows_unparsed": n_bad, "seconds": round(seconds, 1),
                 "note": "Thought2Text used GPT-4o with the same task; the judge model was replaced by a local one"}


# ----------------------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------------------
HEAD = {"bleu1": "BLEU-1", "bleu4": "BLEU-4", "rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L",
        "meteor": "METEOR", "bertscore_f1": "BERTScore", "fluency": "Fluency", "adequacy": "Adequacy",
        "clipscore": "CLIPScore"}
ORDER = ["rouge1", "rouge2", "rougeL", "bleu1", "bleu4", "meteor", "bertscore_f1", "fluency", "adequacy", "clipscore"]


def metrics_table(summary: dict, systems: list[dict], metrics: list[str], objects: dict) -> str:
    cols = [m for m in ORDER if m in metrics]
    L = ["| caption set | " + " | ".join(HEAD[m] for m in cols) + " | object named |",
         "|---|" + "---|" * (len(cols) + 1)]
    for s in systems:
        sm = summary.get(s["system"], {})
        cells = [fmt_metric(m, sm[m]["mean"]) if m in sm else "–" for m in cols]
        label = f"{s['route']} — {s['kind']}"
        L.append(f"| {label} | " + " | ".join(cells) + f" | {objects[s['system']]} |")
    return "\n".join(L)


def paired_table(per: pd.DataFrame, systems: list[dict], metrics: list[str], n_boot: int, seed: int) -> tuple[dict, str]:
    n = per["cond_idx"].nunique()
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    wide = {s["system"]: per[per["system"] == s["system"]].sort_values("cond_idx").reset_index(drop=True) for s in systems}
    routes = [r for r in dict.fromkeys(s["route"] for s in systems) if r not in ("anchor", "upper")]
    comps = [(f"{r}:real", f"{r}:shuffled") for r in routes] + [(f"{r}:real", f"{r}:constant") for r in routes]
    comps += [(f"{a}:real", f"{b}:real") for i, a in enumerate(routes) for b in routes[i + 1:]]
    cols = [m for m in ORDER if m in metrics]
    stats, L = {}, ["| difference (same test conditions) | " + " | ".join(HEAD[m] for m in cols) + " |",
                    "|---|" + "---|" * len(cols)]
    for a, b in comps:
        key = f"{a} − {b}"
        stats[key] = {m: paired_difference(wide[a][m], wide[b][m], idx) for m in cols}
        cells = []
        for m in cols:
            d = stats[key][m]
            k = 100 if m in ("bleu1", "bleu4", "rouge1", "rouge2", "rougeL", "meteor") else 1
            prec = 1 if k == 100 else (3 if m == "bertscore_f1" else 2)
            star = "" if (d["ci95"][0] <= 0 <= d["ci95"][1] or d["value"] != d["value"]) else " \\*"
            cells.append(f"{k * d['value']:+.{prec}f} [{k * d['ci95'][0]:+.{prec}f}, {k * d['ci95'][1]:+.{prec}f}]{star}")
        L.append(f"| {key} | " + " | ".join(cells) + " |")
    return stats, "\n".join(L)


def retrieval_section(root: Path, subject: str, eeg_tag: str) -> str:
    p = root / "results" / "stage5" / subject / eeg_tag / "comparison.json"
    if not p.exists():
        return "_(stage 5 results not found)_"
    c = json.loads(p.read_text())
    L = ["| route | Top-1 | Top-3 | Top-5 | Top-10 | MRR | median rank |", "|---|---|---|---|---|---|---|"]
    for name, s in c["summaries"].items():
        m, ci = s["metrics"], s.get("ci95", {})

        def cell(k):
            v = f"{100 * m[k]:.1f}%"
            return v + (f" [{100 * ci[k][0]:.1f}, {100 * ci[k][1]:.1f}]" if k in ci else "")

        L.append(f"| {s['route']} | {cell('top1')} | {cell('top3')} | {cell('top5')} | {cell('top10')} | "
                 f"{m['mrr']:.3f} | {m['median_rank']:.0f} |")
    return "\n".join(L)


def adapter_section(root: Path, subject: str, tag: str, runs: dict) -> str:
    L = ["| route | val caption loss | shuffled EEG | mean vector | no EEG position |", "|---|---|---|---|---|"]
    for route, r in runs.items():
        p = root / "results" / "stage6" / subject / tag / r["name"] / "summary.json"
        if not p.exists():
            continue
        v = json.loads(p.read_text())["validation_best"]
        L.append(f"| {route} | {v['loss']:.3f} | {v['loss_shuffled_eeg']:.3f} | {v['loss_mean_vector']:.3f} | "
                 f"{v['loss_no_eeg_prompt']:.3f} |")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------------------------------------
def run_stage8(cfg: dict, tag: str | None = None, parts: list[str] | None = None) -> int:
    E, A = cfg["eval8"], cfg["adapter"]
    tag = tag or E.get("tag") or A["tag"]
    subject = cfg["subject"]
    root = Path(cfg["experiment"]["output_root"])
    s7 = root / "results" / "stage7" / subject / tag
    out_root = root / "results" / "stage8" / subject
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("stage8", out / "evaluate.log")
    parts = list(parts or E.get("parts") or ["metrics", "clipscore", "judge", "report"])
    if not E.get("clipscore", {}).get("enabled", True):
        parts = [p for p in parts if p != "clipscore"]
    if not E.get("judge", {}).get("enabled", True):
        parts = [p for p in parts if p != "judge"]

    gen_path = s7 / "generation.json"
    if not gen_path.exists():
        log.info(f"{gen_path} not found — run scripts/stage7_generate.py first")
        return 1
    gen = json.loads(gen_path.read_text())
    ad6 = json.loads((root / "results" / "stage6" / subject / tag / "adapters.json").read_text())
    trained_on = (ad6.get("captions") or {}).get("name")
    if trained_on and trained_on != cfg["captions"]["name"]:           # score against the caption set the adapters learned from
        log.info(f"reference captions: {trained_on} (the set this tag was trained on) instead of {cfg['captions']['name']}")
        cfg["captions"]["name"] = trained_on
    man = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)
    refs = load_captions_checked(cfg, "test", man)                         # reference i belongs to test condition i
    ref_file = caption_paths(cfg["paths"]["captions_dir"], cfg["captions"]["name"], "test")
    concepts, cond = man["concept_name"].tolist(), man["cond_idx"].to_numpy()
    seed, n_boot = int(E.get("seed", 2023)), int(E.get("n_boot", 10000))

    routes, cap_files = {}, {}
    for route, r in gen["runs"].items():
        f = s7 / r["name"] / "test_captions.csv"
        d = pd.read_csv(f, keep_default_na=False).sort_values("cond_idx").reset_index(drop=True)
        if d["cond_idx"].tolist() != cond.tolist() or d["img_relpath"].tolist() != man["img_relpath"].tolist():
            raise ValueError(f"{f}: rows do not match the test manifest")
        sm = json.loads((s7 / r["name"] / "summary.json").read_text())
        routes[route] = {"name": r["name"], "real": d["generated"].tolist(), "shuffled": d["generated_shuffled"].tolist(),
                         "constant": sm["mean_vector_caption"]}
        cap_files[route] = {"file": str(f), "sha256": sha256_file(f)}
    upper = None
    if gen.get("image_upper_bound"):
        f = s7 / gen["image_upper_bound"]["name"] / "test_captions.csv"
        d = pd.read_csv(f, keep_default_na=False).sort_values("cond_idx").reset_index(drop=True)
        if d["cond_idx"].tolist() != cond.tolist():
            raise ValueError(f"{f}: rows do not match the test manifest")
        upper = d["generated"].tolist()
        cap_files["image_upper_bound"] = {"file": str(f), "sha256": sha256_file(f)}
    systems = build_systems(routes, refs, concepts, seed, upper)
    base = pd.concat([pd.DataFrame({"system": s["system"], "route": s["route"], "kind": s["kind"], "cond_idx": cond,
                                    "concept": concepts, "reference": refs, "candidate_raw": s["captions"]})
                      for s in systems], ignore_index=True)
    base["candidate"] = [clean_caption_t2t(c) for c in base["candidate_raw"]]
    base["object_hit"] = [int(mentions_concept(c, k)) for c, k in zip(base["candidate_raw"], base["concept"])]
    log.info(f"tag {tag}: {len(systems)} caption sets x {len(cond)} test conditions = {len(base)} captions; parts {parts}; "
             f"{int((base['candidate'] != base['candidate_raw']).sum())} captions changed by the Thought2Text clean-up")

    device = "cpu"
    if {"metrics", "clipscore"} & set(parts):
        import torch

        device = E.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
    info_path = out / "parts_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if "metrics" in parts:
        df, info["metrics"] = part_metrics(base, E, device, log)
        df.to_csv(out / "text_metrics.csv", index=False)
    if "clipscore" in parts:
        df, info["clipscore"] = part_clipscore(base, cfg, man, E, device, log)
        df.to_csv(out / "clipscore.csv", index=False)
    if "judge" in parts:
        df, info["judge"] = part_judge(base, E, log)
        df.to_csv(out / "judge.csv", index=False)
    save_json(info, info_path)
    if "report" not in parts:
        return 0

    per = base.copy()
    for fn in ("text_metrics.csv", "clipscore.csv", "judge.csv"):
        if (out / fn).exists():
            d = pd.read_csv(out / fn, keep_default_na=False, na_values=[""])
            if d[["system", "cond_idx"]].values.tolist() != per[["system", "cond_idx"]].values.tolist():
                raise ValueError(f"{fn} does not match the current caption sets — rerun that part")
            per = pd.concat([per, d.drop(columns=["system", "cond_idx"])], axis=1)
    metrics = [m for m in ALL_METRICS if m in per.columns]
    per.to_csv(out / "per_caption.csv", index=False)
    summary = summarise(per, metrics)
    objects = {s["system"]: int(per.loc[per["system"] == s["system"], "object_hit"].sum()) for s in systems}
    table = metrics_table(summary, systems, metrics, objects)
    pstats, ptable = paired_table(per, systems, metrics, n_boot, seed)
    n = len(cond)

    head = (f"# Stage 8 — caption evaluation, `{tag}` ({subject})\n\n"
            f"{n} test conditions; every caption is scored against the reference caption of the picture the subject saw "
            f"(metrics as in Thought2Text: {T2T_SOURCE}). BLEU, ROUGE and METEOR are shown ×100; BERTScore is 0–1; "
            f"fluency and adequacy are 1–5, rated by `{info.get('judge', {}).get('model', 'n/a')}`; CLIPScore compares the "
            f"caption with the picture itself. **object named** = number of the {n} captions that contain the object "
            "name as a whole word.\n")
    (out / "metrics_table.md").write_text(head + "\n" + table + "\n")
    pnote = (f"\nMean difference over the same {n} test conditions, 95% bootstrap interval ({n_boot} resamples, seed {seed}). "
             "\\* = the interval does not contain 0.\n")
    (out / "paired_stats.md").write_text(f"# Stage 8 — paired differences, `{tag}` ({subject})\n{pnote}\n{ptable}\n")
    save_json({"tag": tag, "subject": subject, "n": n, "n_boot": n_boot, "seed": seed, "differences": pstats,
               "created": now_str()}, out / "paired_stats.json")

    eeg_tag = ad6.get("eeg_tag", "")
    image_only = set(gen["runs"]) == {"image"}
    if image_only:
        dev = json.loads((root / "results" / "stage6" / subject / tag / gen["runs"]["image"]["name"] / "summary.json").read_text()
                         ).get("dev_unseen_concepts")
        dev_lines = []
        if dev:
            g_, gs_ = dev["generation"], dev["generation_shuffled"]
            dev_lines = ["", f"Unseen-concept dev set ({dev['n_concepts']} training concepts kept out of adapter training, "
                         f"{dev['n_images']} pictures): caption loss {dev['loss']:.3f}; object named in "
                         f"{round(g_['object_rate'] * g_['n'])} of {g_['n']} generated captions (shuffled vectors: "
                         f"{round(gs_['object_rate'] * gs_['n'])}); validation pictures of seen concepts: "
                         f"{100 * dev['val_seen_concepts_only']['object_rate']:.1f}% name the object."]
        final = "\n".join([
            f"# Picture-vector adapter — {subject}, `{tag}` (no EEG)", "",
            f"The adapter was trained on CLIP picture vectors only ({ad6.get('n_soft_tokens', 1)} soft-prompt vector(s), reference "
            f"captions `{cfg['captions']['name']}`). At test time it receives the CLIP vector of each of the {n} test pictures, "
            "whose concepts never occur in training. This shows what the adapter and the LLM can do with a perfect input "
            "vector; it is not an EEG result.", "",
            "## 1. Adapter on the validation split (stage 6): cross-entropy per caption token", "",
            adapter_section(root, subject, tag, gen["runs"]).replace("shuffled EEG", "shuffled vectors").replace("no EEG position", "no vector position"),
            *dev_lines, "",
            "## 2. Captions generated from the test picture vectors (stages 7 and 8)", "", head.split("\n\n", 1)[1], table, "",
            "## 3. Paired differences on the test split", pnote, ptable, "",
            "Rows `real − shuffled`: the same adapter, but every picture gets the vector of another test picture. "
            "Rows `real − constant`: against one fixed caption for all pictures. The anchors in section 2 show the range of "
            "each measure: the reference itself (top) and the reference of another picture (fluent, unrelated).", ""])
    else:
        final = "\n".join([
            f"# Final comparison — {subject}, adapters `{tag}`, EEG models `{eeg_tag}`", "",
            "Route A = contrastive alignment, route B = MSE alignment. Same data split, same LLM, same prompt, same budget.", "",
            "## 1. Retrieval on the test split (stage 5): 200 EEG vectors x 200 candidate pictures", "",
            retrieval_section(root, subject, eeg_tag), "",
            "## 2. Adapters on the validation split (stage 6): cross-entropy per caption token", "",
            adapter_section(root, subject, tag, gen["runs"]), "",
            "## 3. Captions generated from test EEG (stages 7 and 8)", "", head.split("\n\n", 1)[1], table, "",
            "## 4. Is the EEG doing anything? Paired differences on the test split", pnote, ptable, "",
            "Rows `real − shuffled`: the same adapter, but every condition gets the EEG vector of another condition. "
            "Rows `real − constant`: against one fixed caption for all pictures. The anchors in section 3 show the range of "
            "each measure: the reference itself (top) and the reference of another picture (fluent, unrelated).", ""])
    (out / "final_report.md").write_text(final)

    save_json({"tag": tag, "subject": subject, "n_test": n, "systems": [{k: s[k] for k in ("system", "route", "kind")} for s in systems],
               "metrics": summary, "object_named": objects, "paired": pstats, "parts": info,
               "references": {"file": str(ref_file), "sha256": sha256_file(ref_file),
                              "note": "written by a vision-language model with the object name given; not checked by hand"},
               "captions": cap_files, "packages": package_versions(),
               "clean_up": "Thought2Text clean-up applied to the captions being scored (first sentence, unusual symbols removed)",
               "protocol": "scores the fixed stage-7 captions; nothing is generated or trained here",
               "git": git_info(), "created": now_str()}, out / "summary.json")
    with open(out_root / "test_evaluations.jsonl", "a") as f:
        f.write(json.dumps({"time": now_str(), "tag": tag, "subject": subject, "parts": parts, "git": git_info(),
                            "captions_sha256": {r: c["sha256"] for r, c in cap_files.items()}}) + "\n")
    log.info("\n" + head + "\n" + table + "\n\n" + ptable)
    log.info(f"files -> {out}")
    return 0
