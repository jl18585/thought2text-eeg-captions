"""Stage 7: generate one caption per test condition from EEG, for every route.

    test EEG (average of the repetitions, arranged like the training data)
      -> the route's frozen EEG model -> 768-d vector -> the route's adapter -> EEG soft prompt
    [EEG soft prompt + fixed instruction] -> frozen LLM predicts the next token
      -> end token or length limit?  yes: the caption is complete   no: append the token and predict again

Forward pass only; nothing is trained and the test reference captions are not read. The same loop is also run
with shuffled EEG vectors and with the average training EEG vector, so stage 8 has its controls without
loading the LLM again. A tag is generated once and logged; a second run is refused unless forced.

Written per route ($B2L_ROOT/results/stage7/<subject>/<tag>/<name>/):
    test_captions.csv      one row per test condition: generated caption, length, stop reason, mean token
                           log-probability; the same for shuffled EEG
    summary.json           provenance (adapter / EEG checkpoint hashes, prompt, decoding) and text statistics
    test_generation.npz    EEG vectors, soft prompts, token ids and log-probabilities (stays on the server)
and for the tag: generation.json, comparison.md, generate.log; ../test_generations.jsonl is the ledger.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .caption_utils import caption_stats, concept_derangement, mentions_concept
from .data.datasets import load_alignment_data
from .eval_retrieval import load_test_data
from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype
from .models import EEGAligner, adapter_from_checkpoint
from .train_adapter import CaptionLM, build_prompt, eeg_vectors
from .utils import get_logger, git_info, now_str, save_json, sha256_file


def decode_all(lm: CaptionLM, adapter, z: torch.Tensor, max_new_tokens: int, batch_size: int) -> dict:
    """Run the generation loop over all rows of z. -> texts, token ids, stop reasons, token log-probabilities."""
    tokens, reasons, logps = [], [], []
    with torch.no_grad():
        for s in range(0, z.shape[0], batch_size):
            t, r, lp = lm.greedy_decode(adapter(z[s: s + batch_size]), max_new_tokens)
            tokens += t
            reasons += r
            logps += lp
    return {"text": lm.decode_text(tokens), "tokens": tokens, "reason": reasons, "logp": logps}


def text_summary(gen: dict, concepts: list[str], default_caption: str) -> dict:
    texts = gen["text"]
    n = len(texts)
    vc = pd.Series(texts).value_counts()
    return {
        **caption_stats(texts, concepts),
        "tokens_mean": float(np.mean([len(t) for t in gen["tokens"]])),
        "stopped_by_end_token": int(sum(r == "end_token" for r in gen["reason"])),
        "stopped_by_length_limit": int(sum(r == "length_limit" for r in gen["reason"])),
        "mean_token_logprob": float(np.mean([np.mean(lp) for lp in gen["logp"]])),
        "same_as_mean_vector_caption": int(sum(t == default_caption for t in texts)),
        "most_common_caption": {"text": str(vc.index[0]), "count": int(vc.iloc[0])},
        "n": n,
    }


def comparison_markdown(tag: str, subject: str, summaries: dict) -> str:
    image_only = bool(summaries) and all(s["route"] == "image" for s in summaries.values())
    src, vec = ("test picture vectors (no EEG)", "vector") if image_only else ("test EEG", "EEG")
    L = [f"# Stage 7 — captions generated from {src}, `{tag}` ({subject})", "",
         "One caption per test condition and route (greedy decoding). This table only describes the generated "
         "text; it is not the evaluation — stage 8 compares the captions with the pictures and the references.", "",
         f"| route | run | captions | ended by end token | distinct | mean words | object named (real / shuffled {vec}) | "
         f"identical to shuffled-{vec} caption | same as mean-vector caption | most common caption |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        r, sh = s["text_real"], s["text_shuffled_eeg"]
        n = r["n"]
        L.append(f"| {s['route']} | `{name}` | {n} | {r['stopped_by_end_token']} | {r['n_distinct']} | {r['words_mean']:.1f} | "
                 f"{round(r['object_rate'] * n)} / {round(sh['object_rate'] * n)} of {n} | {s['identical_to_shuffled']} | "
                 f"{r['same_as_mean_vector_caption']} | “{r['most_common_caption']['text']}” × {r['most_common_caption']['count']} |")
    L += ["", "- **object named**: the caption contains the object name of the picture as a whole word (plural tolerant; "
              "synonyms do not count). A quick count from the dataset labels, not the stage-8 evaluation.",
          f"- **shuffled {vec}**: every condition gets the {'picture' if image_only else 'EEG'} vector of another test condition.",
          f"- **mean-vector caption**: what the route writes for the average training {'picture' if image_only else 'EEG'} vector: "
          + "; ".join(f"{s['route']}: “{s['mean_vector_caption']}”" for s in summaries.values()) + ".", ""]
    return "\n".join(L)


def run_stage7(cfg: dict, tag: str | None = None, force: bool = False) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    A, G = cfg["adapter"], cfg.get("generate", {})
    L = A["llm"]
    tag = tag or G.get("tag") or A["tag"]
    subject = cfg["subject"]
    root = Path(cfg["experiment"]["output_root"])
    s6 = root / "results" / "stage6" / subject / tag
    out_root = root / "results" / "stage7" / subject
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("stage7", out / "generate.log")

    ad_path = s6 / "adapters.json"
    if not ad_path.exists():
        log.info(f"{ad_path} not found — run scripts/stage6_train_adapter.py first")
        return 1
    ad = json.loads(ad_path.read_text())

    ledger = out_root / "test_generations.jsonl"
    previous = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()] if ledger.exists() else []
    if any(p["tag"] == tag for p in previous) and not force:
        log.info(f"tag {tag} already has captions for the test split (see {ledger}). They are the fixed ones; "
                 "pass --force only if the earlier generation was invalid.")
        return 3

    dev = pick_device(L.get("device", "auto"))
    dtype = torch_dtype(L["dtype"]) if dev.type == "cuda" else torch.float32
    max_new, bs = int(G.get("max_new_tokens", 40)), int(G.get("batch_size", 50))

    # ---- prompt: must be exactly the one the adapters were trained with ----
    tok = AutoTokenizer.from_pretrained(L["name"])
    prompt = build_prompt(tok, A["prompt"])
    if ad["llm"] != L["name"]:
        raise ValueError(f"adapters were trained with {ad['llm']}, this run uses {L['name']}")
    for k in ("rendered", "pre_ids", "post_ids", "end_id"):
        if prompt[k] != ad["prompt"][k]:
            raise ValueError(f"prompt differs from the one used in stage 6 ({k})")
    log.info(f"LLM {L['name']} | prompt identical to stage 6: {prompt['rendered']!r}")

    # ---- test EEG, arranged like the training data (repetition average, N x 1 x C x T, same normalisation) ----
    eeg, feats_te, man = load_test_data(cfg)       # feats_te: unit-length CLIP vectors of the test pictures (upper bound only)
    concepts = man["concept_name"].tolist()
    n = len(man)
    perm, n_same = concept_derangement(concepts, int(G.get("control_seed", 2023)))
    train_data = load_alignment_data(cfg)["train"]
    eeg_train = train_data[0]                                          # only for the average training EEG vector
    # A tag without EEG adapters (adapter trained on picture vectors only): the picture vectors are the input.
    jobs = [(route, a, "eeg") for route, a in ad["adapters"].items()]
    image_only = not jobs and bool(ad.get("image_adapter"))
    if image_only:
        jobs = [("image", ad["image_adapter"], "image")]
    log.info(f"test EEG {eeg.shape} (std {eeg.std():.4f}); {n} conditions; shuffled-EEG control: {n_same} pairs share a concept")

    # ---- frozen LLM ----
    t0 = time.time()
    llm = from_pretrained_dtype(AutoModelForCausalLM, L["name"], dtype).to(dev)
    llm.requires_grad_(False)
    llm.eval()
    lm = CaptionLM(llm, tok, prompt, dev)
    log.info(f"LLM loaded in {time.time() - t0:.0f}s on {dev} ({lm.dtype}); greedy decoding, at most {max_new} new tokens")

    summaries = {}
    for route, a, source in jobs:
        name = a["name"]
        run_dir = out / name
        run_dir.mkdir(parents=True, exist_ok=True)
        ack_path = Path(a["checkpoint_best"])
        ack_sha = sha256_file(ack_path)
        if ack_sha != a["checkpoint_best_sha256"]:
            raise ValueError(f"{name}: adapter file changed since stage 6 (sha256 mismatch)")
        ack = torch.load(ack_path, map_location=dev, weights_only=False)
        if source == "eeg":
            eck_path = Path(ack["eeg_checkpoint"])
            if sha256_file(eck_path) != ack["eeg_checkpoint_sha256"]:
                raise ValueError(f"{name}: EEG checkpoint changed since stage 6 (sha256 mismatch)")
            eck = torch.load(eck_path, map_location=dev, weights_only=False)
            if eck["config"]["prepare"] != cfg["prepare"]:
                raise ValueError(f"{name}: EEG checkpoint was trained with prepare={eck['config']['prepare']}")
            eeg_model = EEGAligner.from_config(eck["config"]["model"]).to(dev)
            eeg_model.load_state_dict(eck["model"])
            z = eeg_vectors(eeg_model, eeg, dev)                             # (200, 768), unit length
            z_mean = F.normalize(eeg_vectors(eeg_model, eeg_train, dev).mean(0, keepdim=True), dim=-1)
            del eeg_model
            s5 = root / "results" / "stage5" / subject / str(ad.get("eeg_tag")) / name / "test_predictions.npz"
            z_check = None
            if s5.exists():                                                  # same vectors as in the retrieval evaluation?
                z_check = float(np.abs(np.load(s5)["z_eeg"] - z.cpu().numpy()).max())
        else:                                                            # picture vectors in place of EEG vectors
            eck_path, eck, z_check = None, {"epoch": None}, None
            z = torch.from_numpy(np.ascontiguousarray(feats_te)).float().to(dev)
            tr = F.normalize(torch.from_numpy(np.ascontiguousarray(train_data[1])).float(), dim=-1)
            z_mean = F.normalize(tr.mean(0, keepdim=True), dim=-1).to(dev)
        adapter = adapter_from_checkpoint(ack).to(dev)
        adapter.eval()
        log.info(f"{name}: adapter {ack_path} (stage-6 step {ack['step']}, {adapter.n_tokens} soft-prompt vector(s)); input: "
                 + (f"EEG checkpoint epoch {eck['epoch']}; max |z - stage-5 z| = {z_check}" if source == "eeg"
                    else "CLIP vectors of the test pictures"))

        t1 = time.time()
        real = decode_all(lm, adapter, z, max_new, bs)
        perm_t = torch.from_numpy(np.asarray(perm)).to(dev)
        shuf = decode_all(lm, adapter, z[perm_t], max_new, bs)
        default = decode_all(lm, adapter, z_mean, max_new, 1)["text"][0]
        seconds = time.time() - t1

        hf_same = None
        k = min(int(G.get("check_hf_generate", 0) or 0), n)
        if k:                                                            # cross-check against transformers' generate()
            with torch.no_grad():
                hf = lm.generate(adapter(z[:k]), max_new)
            hf_same = int(sum(x == y for x, y in zip(hf, real["text"][:k])))
            log.info(f"{name}: own loop vs generate(): {hf_same} of {k} captions identical")

        cond = man["cond_idx"].to_numpy()
        df = pd.DataFrame({
            "cond_idx": cond, "concept": concepts, "img_relpath": man["img_relpath"].to_numpy(),
            "generated": real["text"], "n_tokens": [len(t) for t in real["tokens"]], "stop_reason": real["reason"],
            "mean_logprob": [float(np.mean(lp)) for lp in real["logp"]],
            "object_hit": [int(mentions_concept(t, c)) for t, c in zip(real["text"], concepts)],
            "generated_shuffled": shuf["text"], "shuffled_from_cond_idx": cond[np.asarray(perm)],
            "n_tokens_shuffled": [len(t) for t in shuf["tokens"]], "stop_reason_shuffled": shuf["reason"],
            "mean_logprob_shuffled": [float(np.mean(lp)) for lp in shuf["logp"]],
            "object_hit_shuffled": [int(mentions_concept(t, c)) for t, c in zip(shuf["text"], concepts)],
        })
        df.to_csv(run_dir / "test_captions.csv", index=False)
        with torch.no_grad():
            soft = adapter(z).float().cpu().numpy().reshape(n, -1)          # k soft-prompt vectors side by side
        soft_norm = float(np.linalg.norm(soft.reshape(n, adapter.n_tokens, -1), axis=2).mean())
        unit = soft / np.linalg.norm(soft, axis=1, keepdims=True)
        soft_pair_cos = float(((unit @ unit.T).sum() - n) / (n * (n - 1)))
        Lmax = max(1, max(len(t) for t in real["tokens"]))
        ids = np.full((n, Lmax), -1, dtype=np.int64)
        for i, t in enumerate(real["tokens"]):
            ids[i, : len(t)] = t
        np.savez_compressed(run_dir / "test_generation.npz", z_eeg=z.cpu().numpy().astype(np.float32),
                            soft_prompt=soft.astype(np.float32), token_ids=ids, cond_idx=cond, perm=np.asarray(perm))
        summary = {
            "name": name, "route": route, "tag": tag, "subject": subject, "llm": L["name"], "llm_dtype": str(lm.dtype),
            "decoding": {"method": "greedy (most likely token at every step)", "max_new_tokens": max_new,
                         "end_token": prompt["end_token"], "loop": "own token-by-token loop without cache",
                         "identical_to_hf_generate": None if hf_same is None else f"{hf_same} of {k}"},
            "prompt": {k_: prompt[k_] for k_ in ("mode", "instruction", "rendered", "end_token")},
            "adapter_checkpoint": str(ack_path), "adapter_checkpoint_sha256": ack_sha, "adapter_step": int(ack["step"]),
            "source": source, "n_soft_tokens": adapter.n_tokens,
            "eeg_checkpoint": None if eck_path is None else str(eck_path), "eeg_checkpoint_sha256": ack.get("eeg_checkpoint_sha256"),
            "eeg_checkpoint_epoch": None if eck["epoch"] is None else int(eck["epoch"]), "max_abs_diff_to_stage5_vectors": z_check,
            "input": ({"eeg_shape": list(eeg.shape), "eeg_std": float(eeg.std()),
                       "note": "test EEG is the average of 80 repetitions; training EEG averages 4"} if source == "eeg" else
                      {"note": "unit-length CLIP vectors of the test pictures; no EEG is used for this tag"}),
            "text_real": text_summary(real, concepts, default),
            "text_shuffled_eeg": text_summary(shuf, concepts, default),
            "identical_to_shuffled": int(sum(x == y for x, y in zip(real["text"], shuf["text"]))),
            "mean_vector_caption": default,
            "soft_prompt": {"norm_mean": soft_norm, "pair_cos": soft_pair_cos},
            "seconds": round(seconds, 1),
            "protocol": "forward pass only; adapters chosen on the validation split; test reference captions not read; generated once",
            "torch": torch.__version__, "git": git_info(), "created": now_str(),
        }
        save_json(summary, run_dir / "summary.json")
        r = summary["text_real"]
        log.info(f"{name}: {n} captions in {seconds:.0f}s | ended by end token {r['stopped_by_end_token']} | distinct {r['n_distinct']} | "
                 f"object named {round(r['object_rate'] * n)} (shuffled {round(summary['text_shuffled_eeg']['object_rate'] * n)}) | "
                 f"mean-vector caption: {default!r}")
        for i in np.unique(np.linspace(0, n - 1, 6).astype(int)):
            log.info(f"    {concepts[i]:>18s} -> {real['text'][i]}")
        summaries[name] = summary

    # ---- upper bound, only for tags that have an image-taught adapter: the CLIP vector of the picture itself
    #      goes through that adapter in place of an EEG vector ("what if the EEG vector were perfect") ----
    upper = None
    img = ad.get("image_adapter")
    if img and not image_only:
        ipath = Path(img["checkpoint_best"])
        if sha256_file(ipath) != img["checkpoint_best_sha256"]:
            raise ValueError(f"{img['name']}: adapter file changed since stage 6 (sha256 mismatch)")
        iack = torch.load(ipath, map_location=dev, weights_only=False)
        iad = adapter_from_checkpoint(iack).to(dev)
        iad.eval()
        g = decode_all(lm, iad, torch.from_numpy(np.ascontiguousarray(feats_te)).float().to(dev), max_new, bs)
        idir = out / img["name"]
        idir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"cond_idx": man["cond_idx"].to_numpy(), "concept": concepts, "img_relpath": man["img_relpath"].to_numpy(),
                      "generated": g["text"], "n_tokens": [len(t) for t in g["tokens"]], "stop_reason": g["reason"],
                      "mean_logprob": [float(np.mean(lp)) for lp in g["logp"]],
                      "object_hit": [int(mentions_concept(t, c)) for t, c in zip(g["text"], concepts)]}
                     ).to_csv(idir / "test_captions.csv", index=False)
        ist = caption_stats(g["text"], concepts)
        save_json({"name": img["name"], "tag": tag, "subject": subject, "input": "CLIP image vectors of the test pictures",
                   "adapter_checkpoint": str(ipath), "adapter_checkpoint_sha256": img["checkpoint_best_sha256"],
                   "text": ist, "stopped_by_end_token": int(sum(r == "end_token" for r in g["reason"])),
                   "note": "upper bound, not an EEG result", "git": git_info(), "created": now_str()}, idir / "summary.json")
        upper = {"name": img["name"], "captions": str(idir / "test_captions.csv"),
                 "object_named": int(round(ist["object_rate"] * n)), "n_distinct": ist["n_distinct"]}
        log.info(f"upper bound ({img['name']}, picture vectors instead of EEG): object named {upper['object_named']} of {n}, "
                 f"distinct {ist['n_distinct']}, e.g. {concepts[0]} -> {g['text'][0]!r}")

    md = comparison_markdown(tag, subject, summaries)
    if upper:
        md += (f"\n**Upper bound (not an EEG result)**: the image-taught adapter `{upper['name']}` given the CLIP vector of "
               f"each test picture instead of an EEG vector names the object in {upper['object_named']} of {n} captions "
               f"({upper['n_distinct']} distinct captions).\n")
    (out / "comparison.md").write_text(md)
    save_json({"tag": tag, "subject": subject, "llm": L["name"], "prompt": prompt, "max_new_tokens": max_new,
               "runs": {s["route"]: {"name": nme, "captions": str(out / nme / "test_captions.csv"),
                                     "adapter_checkpoint_sha256": s["adapter_checkpoint_sha256"]}
                        for nme, s in summaries.items()},
               "image_upper_bound": upper,
               "note": "Captions for the 200 test conditions; generated once per tag.", "created": now_str()},
              out / "generation.json")
    with open(ledger, "a") as f:
        f.write(json.dumps({"time": now_str(), "tag": tag, "subject": subject,
                            "rerun": any(p["tag"] == tag for p in previous), "git": git_info(),
                            "runs": {nme: {"adapter_checkpoint_sha256": s["adapter_checkpoint_sha256"],
                                           "n": s["text_real"]["n"], "n_distinct": s["text_real"]["n_distinct"]}
                                     for nme, s in summaries.items()}}) + "\n")
    log.info("\n" + md)
    log.info(f"logged in {ledger}; files -> {out}")
    return 0
