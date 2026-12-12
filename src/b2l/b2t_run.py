"""Entry points of the unified protocol (called by scripts/b2t.py):

    run_vectors   M3/M4 -> vector cache for one frozen EEG encoder (vectors.py)
    run_caption   M5: parts `train` (adapter, training + validation data only), `generate` (test captions, once
                  per tag/experiment, no references read), `refnll` (reference NLL diagnostic, reads references)
    run_eval      M6: one evaluation for every experiment of a tag: text metrics, CLIP, judge, object naming,
                  test retrieval / geometry, paired comparisons declared in the protocol file

Outputs:   $B2L_ROOT/results/b2t/<subject>/<tag>/<experiment>/      small files, copied to the repo by `collect`
           $B2L_ROOT/checkpoints/b2t/<subject>/<tag>/<experiment>/  adapter_best.pt, adapter_last.pt
           $B2L_ROOT/results/b2t/<subject>/<tag>/eval/              per_caption.csv, summary.csv, tables.md, ...
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .caption_systems import (GEN_COLUMNS, PromptBuilder, PromptLM, cache_check, generate_systems, image_plan, quick_text_stats,
                              recenter, reference_nll, reference_nll_for_systems, system_plan, tokenize_refs,
                              train_adapter, write_csv)
from .caption_utils import unigram_f1
from .config import dump_config
from .data.captions import caption_paths, load_captions_checked
from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype
from .label_path import ground_truth_labels, label_correct, predict_labels
from .models import adapter_from_checkpoint
from .utils import get_logger, git_info, now_str, save_json, sha256_file
from .vectors import VectorCache, export_vectors, geometry_report


# ----------------------------------------------------------------------------------------------------------
# shared
# ----------------------------------------------------------------------------------------------------------
def exp_dirs(cfg: dict) -> tuple[Path, Path, Path]:
    B, root = cfg["b2t"], Path(cfg["experiment"]["output_root"])
    if not B.get("experiment"):
        raise ValueError("b2t.experiment is not set")
    tag_root = root / "results" / "b2t" / cfg["subject"] / B["tag"]
    return tag_root / B["experiment"], root / "checkpoints" / "b2t" / cfg["subject"] / B["tag"] / B["experiment"], tag_root


def load_llm(L: dict, dev: torch.device):
    """Frozen LLM + tokenizer (a hub id, or a local directory such as the toy model of the smoke test)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch_dtype(L["dtype"]) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(L["name"])
    llm = from_pretrained_dtype(AutoModelForCausalLM, L["name"], dtype).to(dev)
    llm.requires_grad_(False)
    return llm.eval(), tok, str(dtype)


def _manifests(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    proc = Path(cfg["paths"]["processed_dir"])
    tr = pd.read_csv(proc / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
    te = pd.read_csv(proc / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)
    return tr, te


def _to(dev, a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)


class Inputs:
    """Vectors of one experiment in the adapter's input space, loaded split by split."""

    def __init__(self, cfg: dict, dev: torch.device):
        V = cfg["b2t"]["vectors"]
        self.cache = VectorCache(cfg, V["cache"])
        self.cache.check_split(cfg)
        self.kind, self.transform, self.dev = V.get("input", "eeg"), V.get("transform", "none"), dev
        if self.kind not in ("eeg", "image") or self.transform not in ("none", "recenter"):
            raise ValueError(f"b2t.vectors: input={self.kind!r} transform={self.transform!r} not supported")
        if self.kind == "image" and self.transform != "none":
            raise ValueError("a transform applies to EEG vectors only")
        self._mu = None

    def _means(self):
        if self._mu is None:                                   # statistics from the TRAINING split only
            self._mu = (_to(self.dev, self.cache.get("z_train")).mean(0), _to(self.dev, self.cache.get("img_train")).mean(0))
        return self._mu

    def z(self, split: str) -> torch.Tensor:
        if self.kind == "image":
            return _to(self.dev, self.cache.get(f"img_{split}"))
        z = _to(self.dev, self.cache.get(f"z_{split}"))
        return recenter(z, *self._means()) if self.transform == "recenter" else z

    def image(self, split: str) -> torch.Tensor:
        return _to(self.dev, self.cache.get(f"img_{split}"))

    def concepts(self, split: str) -> list[str]:
        return [str(c) for c in self.cache.get(f"concept_{split}")]

    def cond(self, split: str) -> list[int]:
        return [int(c) for c in self.cache.get(f"cond_{split}")]

    def describe(self) -> dict:
        m = self.cache.meta
        return {"cache": self.cache.name, "input": self.kind, "transform": self.transform, "features": m["features"],
                "dim": m["dim"], "encoder_checkpoint_sha256": m["encoder_checkpoint_sha256"],
                "vectors_sha256": m["vectors_sha256"], "arrays_read": sorted(self.cache.loaded)}


def _retrieval_labels(cfg: dict, split: str, cond: list[int]):
    """Labels for `split` from EEG retrieval over the pictures of that split (the declared gallery)."""
    Lc = cfg["b2t"]["labels"]
    cache = VectorCache(cfg, Lc.get("cache") or cfg["b2t"]["vectors"]["cache"])
    cache.check_split(cfg)
    if [int(c) for c in cache.get(f"cond_{split}")] != list(cond):
        raise ValueError("label cache and vector cache list the samples in a different order")
    n = int(cache.get(f"img_{split}").shape[0])
    gallery = f"{n} {split} pictures, features {cache.meta['features']} (vector cache {cache.name})"
    return predict_labels(cache.get(f"z_{split}"), cache.get(f"img_{split}"), [str(c) for c in cache.get(f"concept_{split}")],
                          gallery, Lc.get("method", "raw"), int(Lc.get("csls_k", 10)))


def _load_adapter(path: Path, dev: torch.device, in_dim: int, n_tokens: int, use_label: bool):
    ck = torch.load(path, map_location=dev, weights_only=False)
    if int(ck["in_dim"]) != in_dim or int(ck.get("n_tokens", 1)) != n_tokens:
        raise ValueError(f"{path}: adapter is {ck['in_dim']} -> {ck.get('n_tokens', 1)} tokens, this experiment needs "
                         f"{in_dim} -> {n_tokens}")
    if bool(ck.get("use_label", False)) != use_label:
        raise ValueError(f"{path}: adapter was trained {'with' if ck.get('use_label') else 'without'} a label in the "
                         "prompt; this experiment is configured the other way")
    return adapter_from_checkpoint(ck).to(dev).eval(), ck


def training_fingerprint(cfg: dict, inp: "Inputs", use_label: bool, init_ck: Path | None, cap_file: Path) -> tuple[str, dict]:
    """Everything that decides the trained adapter weights, and nothing else (no tag, no experiment name, no
    decoding or evaluation setting). Two runs may share weights only if every field is identical:

      training data   - subject, hash of the input vectors, the encoder checkpoint and feature space they came
                        from, input kind and transform, hash of the reference captions
      split           - mode, seed, sizes and the two split hashes
      initial weights - hash of the checkpoint the adapter starts from (None = random initialisation)
      prompt          - system message, template, instruction, chat template, end token, caption length limit
      labels          - in the prompt or not, label encoder, retrieval method, training-sample filter
      loss scope, number of soft tokens, LLM name and dtype, the complete training recipe, seed
    """
    B = cfg["b2t"]
    Lb, A, M = B.get("labels") or {}, B["adapter"], inp.cache.meta
    label_cache = None
    if use_label and inp.kind == "eeg":                         # validation labels (checkpoint selection) come from this encoder
        label_cache = VectorCache(cfg, Lb.get("cache") or B["vectors"]["cache"]).meta["vectors_sha256"]
    train = {k: v for k, v in B["train"].items() if k != "resume"}
    parts = {"subject": str(cfg["subject"]),
             "vectors_sha256": M["vectors_sha256"], "encoder_checkpoint_sha256": M["encoder_checkpoint_sha256"],
             "features": {"name": M["features"], "dim": int(M["dim"])}, "input": inp.kind, "transform": inp.transform,
             "split": {k: M["split"][k] for k in ("mode", "seed", "n_train", "n_val", "train_hash", "val_hash") if k in M["split"]},
             "captions": {"name": cfg["captions"]["name"], "sha256": sha256_file(cap_file)},
             "init_sha256": sha256_file(init_ck) if init_ck else None,
             "prompt": B["prompt"],
             "labels": {"in_prompt": use_label, "label_cache_sha256": label_cache,
                        "method": Lb.get("method", "raw") if use_label else None,
                        "train_filter": Lb.get("train_filter", "none") if use_label else None},
             "loss_scope": train.get("loss_scope", "caption"),
             "n_soft_tokens": int(A["n_soft_tokens"]), "train_enabled": bool(A.get("train_enabled", True)),
             "llm": {"name": B["llm"]["name"], "dtype": B["llm"]["dtype"]},
             "train": train, "seed": int(cfg["experiment"]["seed"])}
    parts = json.loads(json.dumps(parts, sort_keys=True, default=str))      # what a summary.json read back from disk holds
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16], parts


def fingerprint_mismatches(want: dict, got: dict | None) -> list[str]:
    """Field-by-field comparison of two training fingerprints -> readable differences (empty = compatible).
    A source without a recorded fingerprint is never compatible."""
    if not isinstance(got, dict):
        return ["the source has no recorded training fingerprint"]
    out = []
    for k in sorted(set(want) | set(got)):
        a, b = want.get(k, "<absent>"), got.get(k, "<absent>")
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            out += [f"{k}.{kk}: source={b.get(kk, '<absent>')!r} != target={a.get(kk, '<absent>')!r}"
                    for kk in sorted(set(a) | set(b)) if a.get(kk, "<absent>") != b.get(kk, "<absent>")]
        else:
            out.append(f"{k}: source={b!r} != target={a!r}")
    return out


def _reuse_candidate(summary_file: Path, fp_parts: dict) -> tuple[Path | None, dict, list[str]]:
    """(checkpoint, summary, reasons it cannot be reused). The checkpoint must be a finished, originally trained
    adapter whose file still has the recorded hash."""
    d = json.loads(summary_file.read_text())
    why = fingerprint_mismatches(fp_parts, d.get("train_fingerprint_parts"))
    ck = Path(d.get("checkpoint_best") or "")
    if d.get("stop_reason") not in ("max_epochs", "early_stop"):
        why.append(f"source training did not finish (stop_reason {d.get('stop_reason')!r})")
    if d.get("reused_from"):
        why.append("source is itself a copy; reuse the original run")
    if not ck.is_file():
        why.append(f"checkpoint file missing: {ck}")
    elif sha256_file(ck) != d.get("adapter_sha256"):
        why.append("checkpoint file does not have the recorded sha256")
    return (ck if not why else None), d, why


def find_compatible_adapter(cfg: dict, fp_parts: dict, own: Path) -> tuple[Path, dict, Path] | None:
    """Adapter to copy instead of training, or None.

    adapter.reuse_from = "<tag>/<experiment>": that run is verified field by field and its checkpoint hash is
    checked; any difference is an error (nothing is trained silently instead).
    Otherwise (adapter.reuse_compatible): the first finished run under any tag whose fingerprint is identical
    in every field. Runs with another number of soft tokens, prompt, loss scope, split, data, initial
    checkpoint or recipe can never match - in particular k = 1 and k = 16 never share an adapter."""
    root = Path(cfg["experiment"]["output_root"]) / "results" / "b2t" / cfg["subject"]
    A = cfg["b2t"]["adapter"]
    if A.get("reuse_from"):
        f = root / str(A["reuse_from"]) / "summary.json"
        if not f.exists():
            raise FileNotFoundError(f"adapter.reuse_from={A['reuse_from']!r}: {f} not found - run that experiment first")
        ck, d, why = _reuse_candidate(f, fp_parts)
        if why:
            raise ValueError(f"incompatible adapter reuse from {A['reuse_from']!r}: " + "; ".join(why))
        return ck, d, f.parent
    if not A.get("reuse_compatible", True):
        return None
    for f in sorted(root.glob("*/*/summary.json")):
        if f.parent == own:
            continue
        ck, d, why = _reuse_candidate(f, fp_parts)
        if not why:
            return ck, d, f.parent
    return None


def run_vectors(cfg: dict, name: str, checkpoint: str, force: bool = False) -> int:
    from .vectors import cache_dir
    old = cache_dir(cfg, name) / "meta.json"
    if old.exists() and not force:
        if json.loads(old.read_text())["encoder_checkpoint_sha256"] == sha256_file(checkpoint):
            print(f"[vectors] {name}: cache of this checkpoint exists -> kept")
            return 0
        print(f"[vectors] {name}: a cache with this name exists for ANOTHER checkpoint; use a new name or --force")
        return 2
    meta = export_vectors(cfg, name, checkpoint, force=force)
    save_json(meta, Path(cfg["experiment"]["output_root"]) / "results" / "b2t" / cfg["subject"] / "vector_caches" / f"{name}.json")
    g = meta["val_geometry"]
    print(f"[vectors] {name}: features {meta['features']} ({meta['dim']}-d), n = {meta['n']}; validation ({g['n']}-way): "
          f"Top-1 {100 * g['top1']:.1f}% Top-5 {100 * g['top5']:.1f}% MRR {g['mrr']:.3f} | CSLS Top-5 {100 * g['csls_top5']:.1f}% | "
          f"cos to own picture {g['cos_true']:.3f} | pairwise cos EEG {g['pair_cos_eeg']:.3f} / picture {g['pair_cos_img']:.3f}")
    return 0


# ----------------------------------------------------------------------------------------------------------
# M5
# ----------------------------------------------------------------------------------------------------------
def run_caption(cfg: dict, parts: list[str] | None = None, force: bool = False) -> int:
    B = cfg["b2t"]
    A, G, Lb = B["adapter"], B["generate"], B.get("labels") or {}
    use_label = bool(Lb.get("enabled", False))
    explicit = bool(parts)
    parts = list(parts or ["train", "generate", "refnll"])
    out, ck_dir, tag_root = exp_dirs(cfg)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"b2t.{B['tag']}.{B['experiment']}", out / "run.log")
    dump_config(cfg, out / "config.yaml")
    dev = pick_device(B["llm"].get("device", "auto"))
    ident = {"protocol": B["protocol"], "tag": B["tag"], "experiment": B["experiment"]}
    ledger = tag_root / "test_generations.jsonl"
    if "generate" in parts and ledger.exists() and not force:
        if any(json.loads(ln)["experiment"] == B["experiment"] for ln in ledger.read_text().splitlines() if ln.strip()):
            log.info(f"{B['experiment']}: test captions already exist for tag {B['tag']} (see {ledger}); they are the fixed "
                     "result. Use a new tag for a changed system, or --force if the earlier run was invalid.")
            parts = [p for p in parts if p != "generate"] if explicit else []
            if not parts:
                return 3

    man_tr, man_te = _manifests(cfg)
    inp = Inputs(cfg, dev)
    caps_all = load_captions_checked(cfg, "train", man_tr)                 # index = cond_idx of the training partition
    cap_file = caption_paths(cfg["paths"]["captions_dir"], cfg["captions"]["name"], "train")
    llm, tok, dtype = load_llm(B["llm"], dev)
    builder = PromptBuilder(tok, B["prompt"])
    lm = PromptLM(llm, tok, dev, builder.end_id)
    k = int(A.get("n_soft_tokens", 1))
    max_tok = int(B["prompt"].get("max_caption_tokens", 48))
    log.info(f"{B['experiment']} | protocol {B['protocol']} | LLM {B['llm'].get('name')} ({dtype}) on {dev} | vectors "
             f"{inp.cache.name} ({inp.kind}, transform {inp.transform}) | label in prompt: {use_label} | {k} soft tokens | parts {parts}")
    log.info(f"prompt: {builder.describe('LABEL' if use_label else None, True)['rendered']!r}")

    init_ck = None
    if A.get("init_from"):
        init_ck = Path(cfg["experiment"]["output_root"]) / "checkpoints" / "b2t" / cfg["subject"] / B["tag"] / A["init_from"] / "adapter_best.pt"
        if not init_ck.exists():
            raise FileNotFoundError(f"{init_ck} missing — run experiment {A['init_from']!r} first")

    # ------------------------------------------------------------------ train (training + validation only)
    if B.get("tag") is None or A.get("n_soft_tokens") is None:
        raise ValueError("b2t.tag and b2t.adapter.n_soft_tokens are set by the group: run with --group k1 or --group k16")
    train_fp, fp_parts = training_fingerprint(cfg, inp, use_label, init_ck, cap_file)
    if "train" in parts and not force and (out / "summary.json").exists() and (ck_dir / "adapter_best.pt").exists():
        done = json.loads((out / "summary.json").read_text())
        if done.get("train_fingerprint") == train_fp and done.get("adapter_sha256") == sha256_file(ck_dir / "adapter_best.pt") \
                and (out / "val_captions.csv").exists():
            log.info(f"{B['experiment']}: finished adapter of this configuration is on disk -> training kept")
            parts = [p for p in parts if p != "train"]
        elif done.get("train_fingerprint") not in (None, train_fp):
            diff = fingerprint_mismatches(fp_parts, done.get("train_fingerprint_parts"))
            raise ValueError(f"{out} holds results of a different configuration ({'; '.join(diff[:6])}); use a new tag or --force")
    if "train" in parts:
        z_tr, z_va = inp.z("train"), inp.z("val")
        con_tr, con_va, cond_tr, cond_va = inp.concepts("train"), inp.concepts("val"), inp.cond("train"), inp.cond("val")
        refs_tr, refs_va = [caps_all[c] for c in cond_tr], [caps_all[c] for c in cond_va]
        cap_tr, len_tr, tr_trunc = tokenize_refs(tok, refs_tr, builder.end_id, max_tok)
        cap_va, len_va, _ = tokenize_refs(tok, refs_va, builder.end_id, max_tok)
        data = {"z_tr": z_tr, "z_va": z_va, "cap_tr": cap_tr.to(dev), "len_tr": len_tr.to(dev), "cap_va": cap_va.to(dev),
                "len_va": len_va.to(dev), "concepts_va": con_va,
                "data_id": f"{inp.cache.meta['vectors_sha256']}|{inp.kind}|{inp.transform}|{cfg['captions']['name']}"}
        lab_va_pred, label_info = None, None
        if use_label:
            data["labels_tr"] = ground_truth_labels(con_tr).labels          # as in Thought2Text: true label during training
            data["labels_va_true"] = ground_truth_labels(con_va).labels
            if inp.kind == "image":
                data["labels_va_infer"] = data["labels_va_true"]            # picture stage: no EEG, validation uses the true label
            else:
                lab_va_pred = _retrieval_labels(cfg, "val", cond_va)
                data["labels_va_infer"] = lab_va_pred.labels
                acc = float(np.mean(label_correct(lab_va_pred, con_va)))
                # How often would retrieval name the right concept on the TRAINING pictures? Thought2Text trains
                # stage 3 only on samples whose predicted label is right (datautils.Filter); this is that subset.
                tr_ok = np.asarray(label_correct(_retrieval_labels(cfg, "train", cond_tr), con_tr))
                label_info = {"val_gallery": lab_va_pred.gallery, "val_label_accuracy": acc,
                              "train_label_accuracy": float(tr_ok.mean()), "train_filter": Lb.get("train_filter", "none"),
                              "n_train_before_filter": int(len(tr_ok))}
                log.info(f"labels from retrieval ({lab_va_pred.meta['method']}): validation {100 * acc:.1f}% correct ({lab_va_pred.gallery}); "
                         f"training {100 * tr_ok.mean():.1f}% correct among {len(tr_ok)} training pictures")
                if Lb.get("train_filter", "none") == "predicted_correct":
                    keep = torch.from_numpy(np.flatnonzero(tr_ok)).to(dev)
                    data.update({"z_tr": z_tr[keep], "cap_tr": data["cap_tr"][keep], "len_tr": data["len_tr"][keep],
                                 "labels_tr": [data["labels_tr"][int(i)] for i in keep]})
                    log.info(f"train_filter=predicted_correct: {len(keep)} of {len(tr_ok)} training samples kept")
                elif Lb.get("train_filter", "none") != "none":
                    raise ValueError("labels.train_filter must be none or predicted_correct")
                label_info["n_train_after_filter"] = int(data["z_tr"].shape[0])
        spec = {"n_soft_tokens": k, "seed": int(cfg["experiment"]["seed"]), "train": B["train"], "eval": B.get("eval", {})}
        with torch.no_grad():
            w = lm.emb.weight
            med = float(torch.cat([w[i: i + 20000].float().norm(dim=-1) for i in range(0, w.shape[0], 20000)]).median())
        init_state = None
        if init_ck is not None:
            _, ck0 = _load_adapter(init_ck, dev, z_tr.shape[1], k, use_label)
            init_state = ck0["adapter"]
        compatible = find_compatible_adapter(cfg, fp_parts, out) if (A.get("train_enabled", True) and not force
                                                                     and not (ck_dir / "adapter_last.pt").exists()) else None
        if compatible is not None:                                          # identical training -> identical weights: copy, do not retrain
            src_ck, src, src_dir = compatible
            ck_dir.mkdir(parents=True, exist_ok=True)
            torch.save(torch.load(src_ck, map_location="cpu", weights_only=False), ck_dir / "adapter_best.pt")
            if (src_dir / "metrics.csv").exists():
                (out / "metrics.csv").write_text((src_dir / "metrics.csv").read_text())
            summary = {**src, "reused_from": {"protocol": src.get("protocol"), "tag": src.get("tag"), "experiment": src.get("experiment"),
                                               "checkpoint": str(src_ck), "adapter_sha256": src.get("adapter_sha256"),
                                               "verified_fields": sorted(fp_parts), "explicit": bool(A.get("reuse_from")),
                                               "reason": "every field of the training fingerprint is identical and the "
                                                         "checkpoint file has the recorded sha256"},
                       "checkpoint_best": str(ck_dir / "adapter_best.pt"), "created": now_str()}
            log.info(f"{B['experiment']}: weights reused from {src_ck} (same training fingerprint {train_fp}); nothing retrained")
        elif A.get("train_enabled", True):
            summary = train_adapter(lm, builder, data, spec, out, ck_dir, log, init_state, med)
        else:                                                               # frozen adapter from another experiment
            if init_ck is None:
                raise ValueError("adapter.train_enabled=false needs adapter.init_from")
            ck_dir.mkdir(parents=True, exist_ok=True)
            ad, ck0 = _load_adapter(init_ck, dev, z_tr.shape[1], k, use_label)
            torch.save({**ck0, "frozen_copy_of": str(init_ck)}, ck_dir / "adapter_best.pt")
            lab = data.get("labels_va_infer") or [None] * z_va.shape[0]
            r, _ = reference_nll(lm, builder, ad, z_va, lab, data["cap_va"], data["len_va"], int(B.get("eval", {}).get("batch_size", 64)))
            summary = {"n_train": 0, "n_val": int(z_va.shape[0]), "use_label": use_label, "n_soft_tokens": k,
                       "stop_reason": "not trained (frozen adapter)", "frozen_copy_of": str(init_ck),
                       "best_metrics": {"val_loss": r["loss"], "val_tok_acc": r["tok_acc"]}, "git": git_info(), "created": now_str()}
            save_json(summary, out / "summary.json")
        summary.update({"experiment": B["experiment"], "protocol": B["protocol"], "tag": B["tag"], "train_fingerprint": train_fp,
                        "train_fingerprint_parts": fp_parts, "labels": label_info, "inputs": inp.describe(),
                        "captions": {"name": cfg["captions"]["name"], "sha256": sha256_file(cap_file), "n_truncated_train": tr_trunc},
                        "llm": B["llm"].get("name"), "llm_dtype": dtype, "init_from": A.get("init_from"),
                        "init_sha256": sha256_file(init_ck) if init_ck else None,
                        "adapter_sha256": sha256_file(ck_dir / "adapter_best.pt")})
        save_json(summary, out / "summary.json")

        # validation captions of the chosen adapter: semantic check without touching the test split
        adapter, _ = _load_adapter(ck_dir / "adapter_best.pt", dev, z_tr.shape[1], k, use_label)
        z_mean = F.normalize(z_tr.mean(0, keepdim=True), dim=-1)
        # picture stage: validation labels are the true ones (declared reference systems)
        plan = image_plan(use_label, "true") if inp.kind == "image" else system_plan(use_label, False, False)
        keep = set(G.get("val_systems") or [p["system"] for p in plan[:2]])
        plan = [p for p in plan if p["system"] in keep]
        n_va = z_va.shape[0]
        lim = int(G.get("val_limit") or 0)
        pick = np.unique(np.linspace(0, n_va - 1, min(lim, n_va)).astype(int)) if lim else np.arange(n_va)   # evenly spaced subset
        sub = lambda ls: None if ls is None else ls.take(pick)                                              # noqa: E731
        t_gen = time.time()
        rows = generate_systems(lm, builder, adapter, z_va[torch.from_numpy(pick).to(dev)], z_mean, [con_va[i] for i in pick],
                                [cond_va[i] for i in pick], plan, G, {**ident, "split": "val"}, labels_pred=sub(lab_va_pred),
                                labels_true=sub(ground_truth_labels(con_va)) if use_label else None, log=log)
        t_gen = time.time() - t_gen
        ref_by = dict(zip(cond_va, refs_va))
        for r in rows:
            r["reference"] = ref_by[r["sample_id"]]
        write_csv(out / "val_captions.csv", rows, GEN_COLUMNS + ["reference"])
        # the same validation rows decoded with and without the key/value cache (real model, no test data involved)
        n_chk = min(int(G.get("check_no_cache", 8) or 0), len(pick)) if G.get("use_cache", True) else 0
        val_chk = None
        if n_chk and plan and plan[0]["soft"] == "real":
            sel = torch.from_numpy(pick[:n_chk]).to(dev)
            lab_src = (data.get("labels_va_infer") if plan[0]["label"] == "pred" else
                       data.get("labels_va_true") if plan[0]["label"] == "true" else None)
            lab0 = [lab_src[int(i)] for i in pick[:n_chk]] if lab_src is not None else [None] * n_chk
            val_chk = cache_check(lm, builder, adapter, z_va[sel], lab0, int(G["max_new_tokens"]), float(G.get("repetition_penalty", 1.0)))
            log.info(f"validation: cached vs uncached decoding on {val_chk['n']} rows -> {val_chk['identical_captions']} identical captions "
                     f"(prompt lengths {val_chk['prompt_tokens_min_max']})")
        stops = {st: int(sum(r["stop_reason"] == st for r in rows)) for st in ("end_token", "length_limit")}
        save_json({"systems": quick_text_stats(rows), "n_val": len(cond_va), "n_generated_per_system": int(len(pick)),
                   "stop_reasons": stops, "tokens_generated_min_mean_max": [int(min(r["n_tokens"] for r in rows)),
                                                                            round(float(np.mean([r["n_tokens"] for r in rows])), 2),
                                                                            int(max(r["n_tokens"] for r in rows))],
                   "cache_check": val_chk, "decoding": "greedy, key/value cache" if G.get("use_cache", True) else "greedy, no cache",
                   "seconds": round(t_gen, 1), "captions_per_second": round(len(rows) / max(t_gen, 1e-9), 2),
                   "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None,
                   "unigram_f1": {s: float(np.mean([unigram_f1(r["candidate"], r["reference"]) for r in rows if r["system"] == s]))
                                  for s in dict.fromkeys(r["system"] for r in rows)},
                   "created": now_str()}, out / "val_generation.json")
        del z_tr, z_va

    # ------------------------------------------------------------------ generate (test; references not read)
    plan_te = None
    if {"generate", "refnll"} & set(parts):
        z_te, con_te, cond_te = inp.z("test"), inp.concepts("test"), inp.cond("test")
        z_mean = F.normalize(inp.z("train").mean(0, keepdim=True), dim=-1)
        adapter, ck = _load_adapter(ck_dir / "adapter_best.pt", dev, z_te.shape[1], k, use_label)
        labels_pred = _retrieval_labels(cfg, "test", cond_te) if use_label else None
        labels_true = ground_truth_labels(con_te) if (use_label and G.get("reference_label", True)) else None
        if inp.kind == "image":
            plan_te, z_img = image_plan(use_label), None
        else:
            plan_te, z_img = system_plan(use_label, True, labels_true is not None), inp.image("test")
    if "generate" in parts:
        t0 = time.time()
        rows = generate_systems(lm, builder, adapter, z_te, z_mean, con_te, cond_te, plan_te, G, {**ident, "split": "test"},
                                labels_pred=labels_pred, labels_true=labels_true, z_image=z_img, log=log)
        write_csv(out / "test_captions.csv", rows, GEN_COLUMNS)
        n_chk = min(int(G.get("check_no_cache", 8) or 0), len(cond_te)) if G.get("use_cache", True) else 0
        first = plan_te[0]
        chk = None
        if n_chk and first["soft"] == "real":
            lab0 = (labels_pred.labels[:n_chk] if first["label"] == "pred" else [None] * n_chk)
            chk = cache_check(lm, builder, adapter, z_te[:n_chk], lab0, int(G["max_new_tokens"]), float(G.get("repetition_penalty", 1.0)))
            log.info(f"key/value-cache decoding vs full re-encoding on {chk['n']} samples: {chk['identical_captions']} identical captions")
        gen = {**ident, "split": "test", "n": len(cond_te), "systems": plan_te,
               "decoding": {"method": "greedy, key/value cache" if G.get("use_cache", True) else "greedy, full re-encoding at every step",
                            "max_new_tokens": int(G["max_new_tokens"]), "repetition_penalty": float(G.get("repetition_penalty", 1.0)),
                            "sampling": False, "same_for_every_system": True, "cache_check": chk},
               "prompt": builder.describe(labels_pred.labels[0] if labels_pred else None, True),
               "inputs": inp.describe(), "adapter_sha256": sha256_file(ck_dir / "adapter_best.pt"), "adapter_step": int(ck.get("step", -1)),
               "labels": None if labels_pred is None else {"source": labels_pred.source, "gallery": labels_pred.gallery, **labels_pred.meta,
                                                           "n_correct": int(sum(label_correct(labels_pred, con_te)))},
               "text_stats": quick_text_stats(rows), "seconds": round(time.time() - t0, 1),
               "test_references_read": False, "llm": B["llm"].get("name"), "llm_dtype": dtype, "git": git_info(), "created": now_str()}
        save_json(gen, out / "generation.json")
        with open(ledger, "a") as f:
            f.write(json.dumps({**ident, "created": gen["created"], "git": gen["git"]["commit"], "forced": bool(force),
                                "adapter_sha256": gen["adapter_sha256"], "captions_sha256": sha256_file(out / "test_captions.csv")}) + "\n")
    if "refnll" in parts:
        refs = load_captions_checked(cfg, "test", man_te)                   # reference i belongs to test condition i
        cap_te, len_te, _ = tokenize_refs(tok, [refs[c] for c in cond_te], builder.end_id, max_tok)
        per = reference_nll_for_systems(lm, builder, adapter, z_te, z_mean, con_te, plan_te, cap_te.to(dev), len_te.to(dev), G,
                                        labels_pred=labels_pred, labels_true=labels_true, z_image=z_img)
        write_csv(out / "test_ref_nll.csv", [{"system": s, "sample_id": c, "ref_nll": float(v)}
                                             for s, arr in per.items() for c, v in zip(cond_te, arr)])
        log.info("reference NLL (diagnostic, not a selection criterion): " +
                 ", ".join(f"{s} {float(np.mean(a)):.3f}" for s, a in per.items()))
    return 0


# ----------------------------------------------------------------------------------------------------------
# M6
# ----------------------------------------------------------------------------------------------------------
def _clip_text_features(texts: list[str], model_name: str, device: str, bs: int = 128) -> dict[str, np.ndarray]:
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    tk = CLIPTokenizer.from_pretrained(model_name)
    feats = {}
    with torch.no_grad():
        for s in range(0, len(texts), bs):
            chunk = [t if t.strip() else "." for t in texts[s: s + bs]]
            enc = tk(chunk, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            pooled = model.text_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).pooler_output
            f = F.normalize(model.text_projection(pooled).float(), dim=-1).cpu().numpy()
            feats.update(dict(zip(texts[s: s + bs], f)))
    return feats


def run_decode_check(cfg: dict, n: int = 16) -> int:
    """Diagnostic on VALIDATION rows of a trained adapter (no test data): cached batch decoding vs uncached batch
    decoding vs every row decoded alone, in the LLM dtype of the config. Run it once in float32 (rounding small
    enough to show that the three are the same computation) and once in bfloat16 (the dtype of the experiments)."""
    B = cfg["b2t"]
    A, G, Lb = B["adapter"], B["generate"], B.get("labels") or {}
    use_label = bool(Lb.get("enabled", False))
    out, ck_dir, _ = exp_dirs(cfg)
    dev = pick_device(B["llm"].get("device", "auto"))
    inp = Inputs(cfg, dev)
    llm, tok, dtype = load_llm(B["llm"], dev)
    builder = PromptBuilder(tok, B["prompt"])
    lm = PromptLM(llm, tok, dev, builder.end_id)
    z_va, con_va, cond_va = inp.z("val"), inp.concepts("val"), inp.cond("val")
    adapter, _ = _load_adapter(ck_dir / "adapter_best.pt", dev, z_va.shape[1], int(A["n_soft_tokens"]), use_label)
    pick = np.unique(np.linspace(0, z_va.shape[0] - 1, int(n)).astype(int))
    if not use_label:
        labels = [None] * len(pick)
    elif inp.kind == "image":
        labels = [ground_truth_labels(con_va).labels[int(i)] for i in pick]         # picture stage: validation uses the true label
    else:
        labels = [_retrieval_labels(cfg, "val", cond_va).labels[int(i)] for i in pick]
    with torch.no_grad():
        res = cache_check(lm, builder, adapter, z_va[torch.from_numpy(pick).to(dev)], labels, int(G["max_new_tokens"]),
                          float(G.get("repetition_penalty", 1.0)), single_rows=True)
    res.update({"experiment": B["experiment"], "tag": B["tag"], "split": "val", "llm": B["llm"]["name"], "llm_dtype": str(dtype),
                "n_soft_tokens": int(A["n_soft_tokens"]), "label_in_prompt": use_label, "git": git_info(), "created": now_str(),
                "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None})
    save_json(res, out / f"decode_check_{res['dtype']}.json")
    print(json.dumps({k: v for k, v in res.items() if k != "git"}, indent=1))
    return 0


def run_eval(cfg: dict, parts: list[str] | None = None, comparisons: list[dict] | None = None) -> int:
    """Score every experiment of the tag with the same references, judge and CLIP model.

    parts: retrieval metrics clip judge report (each writes its own file; `report` merges what exists)."""
    from . import unified_eval as U
    from .caption_utils import concept_derangement
    from .data.datasets import load_features_checked
    from .text_eval import clean_caption_t2t

    B, E = cfg["b2t"], cfg["b2t"].get("evaluation") or {}
    root = Path(cfg["experiment"]["output_root"])
    tag_root = root / "results" / "b2t" / cfg["subject"] / B["tag"]
    out = tag_root / "eval"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"b2t.{B['tag']}.eval", out / "evaluate.log")
    parts = list(parts or E.get("parts") or ["retrieval", "metrics", "clip", "judge", "report"])
    exps = E.get("experiments") or sorted(p.parent.name for p in tag_root.glob("*/test_captions.csv"))
    if not exps:
        log.info(f"no test captions under {tag_root} — run the caption experiments first")
        return 1
    _, man = _manifests(cfg)
    refs = load_captions_checked(cfg, "test", man)
    concepts, cond = man["concept_name"].tolist(), man["cond_idx"].tolist()
    seed, n_boot = int(E.get("seed", 2023)), int(E.get("n_boot", 10000))

    frames = []
    for e in exps:
        d = pd.read_csv(tag_root / e / "test_captions.csv", keep_default_na=False)
        if d["protocol"].nunique() != 1 or d["protocol"].iloc[0] != B["protocol"]:
            raise ValueError(f"{e}: captions were generated under protocol {d['protocol'].unique()}, evaluation is {B['protocol']}")
        for s, g in d.groupby("system"):
            if sorted(g["sample_id"].tolist()) != sorted(cond):
                raise ValueError(f"{e}/{s}: sample ids differ from the test manifest")
        nf = tag_root / e / "test_ref_nll.csv"
        if nf.exists():
            d = d.merge(pd.read_csv(nf), on=["system", "sample_id"], how="left", validate="one_to_one")
        frames.append(d)
    perm, _ = concept_derangement(concepts, seed)
    anchor = {"protocol": B["protocol"], "tag": B["tag"], "experiment": "anchor", "split": "test", "sample_id": cond, "concept": concepts}
    frames.append(pd.DataFrame({**anchor, "system": "anchor:reference_shuffled", "candidate_raw": [refs[int(j)] for j in perm]}))
    frames.append(pd.DataFrame({**anchor, "system": "anchor:reference", "candidate_raw": refs}))
    base = pd.concat(frames, ignore_index=True)
    base["candidate_raw"] = base["candidate_raw"].astype(str)
    base["candidate"] = [clean_caption_t2t(c) for c in base["candidate_raw"]]      # Thought2Text clean-up, for the text metrics
    base["reference"] = [refs[int(c)] for c in base["sample_id"]]
    base["uid"] = base["experiment"] + "|" + base["system"]
    key = base[["uid", "sample_id"]].rename(columns={"uid": "system", "sample_id": "cond_idx"})
    legacy = pd.concat([key, base[["reference", "candidate", "candidate_raw"]]], axis=1)
    log.info(f"tag {B['tag']}: experiments {exps}; {base['uid'].nunique()} caption sets, {len(base)} captions; parts {parts}")
    info_path = out / "parts_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    device = E.get("device", "auto")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    if "retrieval" in parts:                                   # M4 on the test split, once per vector cache
        caches = sorted({json.loads((tag_root / e / "generation.json").read_text())["inputs"]["cache"] for e in exps}
                        | set(E.get("retrieval_caches") or []))
        rows = []
        for name in caches:
            c = VectorCache(cfg, name)
            g = geometry_report(torch.from_numpy(c.get("z_test")), torch.from_numpy(c.get("img_test")), int(E.get("csls_k", 10)))
            rows.append({"cache": name, "features": c.meta["features"], "candidates": f"{g['n']} test pictures", **g,
                         **{f"val_{k}": v for k, v in c.meta["val_geometry"].items() if k in ("top1", "top5", "mrr", "cos_true")}})
        write_csv(out / "retrieval_geometry.csv", rows)
        info["retrieval"] = {"caches": caches, "note": "raw cosine and CSLS reported side by side; CSLS neighbourhoods are computed "
                             "from the test queries and test candidates themselves (transductive)"}
    if "metrics" in parts:
        from .evaluate_captions import part_metrics
        df, info["metrics"] = part_metrics(legacy, E, device, log)
        df.to_csv(out / "text_metrics.csv", index=False)
    if "clip" in parts:
        C = E["clip"]
        fcfg = {**cfg, "features": {"name": C.get("image_features", "clip_vitl14"), "dim": int(C.get("dim", 768))}}
        img = load_features_checked(fcfg, "test", man).astype(np.float32)
        img /= np.linalg.norm(img, axis=1, keepdims=True)
        feats = _clip_text_features(sorted(set(base["candidate_raw"])), C["model_name"], device)
        row_of = {int(c): i for i, c in enumerate(cond)}
        U.clip_table(base, feats, img, row_of, float(C.get("weight", 2.5)), int(C.get("csls_k", 10))).to_csv(out / "clip.csv", index=False)
        info["clip"] = {"model": C["model_name"], "weight": float(C.get("weight", 2.5)), "image_features": fcfg["features"]["name"],
                        "candidates": f"{len(cond)} test pictures", "csls_k": int(C.get("csls_k", 10))}
    if "judge" in parts:
        from .evaluate_captions import part_judge
        df, info["judge"] = part_judge(legacy, E, log)
        df.to_csv(out / "judge.csv", index=False)
    save_json(info, info_path)
    if "report" not in parts:
        return 0

    per = base.copy()
    for fn in ("text_metrics.csv", "clip.csv", "judge.csv"):
        if (out / fn).exists():
            d = pd.read_csv(out / fn, keep_default_na=False, na_values=[""])
            if d[["system", "cond_idx"]].values.tolist() != key.values.tolist():
                raise ValueError(f"{fn} does not match the current caption sets — rerun that part")
            per = pd.concat([per, d.drop(columns=["system", "cond_idx"])], axis=1)
    aliases = U.load_aliases(E.get("alias_file"))
    named = [U.obj_named(c, k, aliases) for c, k in zip(per["candidate_raw"], per["concept"])]
    per["obj_named"], per["obj_named_alias"] = [float(a) for a, _ in named], [float(b) for _, b in named]
    per.drop(columns=["uid"]).to_csv(out / "per_caption.csv", index=False)
    summary = U.summarise(per)
    summary.to_csv(out / "summary.csv", index=False)
    scaling = U.check_clipscore_scaling(per, float((E.get("clip") or {}).get("weight", 2.5)))
    md = [f"# Unified evaluation — tag `{B['tag']}`, {cfg['subject']}, protocol `{B['protocol']}`", "",
          f"{len(cond)} test conditions, reference captions `{cfg['captions']['name']}`. Systems marked as references use the "
          "picture feature or the true label and are not EEG results. Rows of another tag (another soft-token count) are in "
          "that tag's own file and are not compared here.", ""]
    lab_rows = []
    for e in exps:                                              # label accuracy of every label experiment, with its gallery
        gj = json.loads((tag_root / e / "generation.json").read_text())
        if gj.get("labels"):
            lab_rows.append(f"| {e} | {gj['labels'].get('gallery', '')} | {gj['labels'].get('method', '')} | "
                            f"{100 * gj['labels']['n_correct'] / gj['n']:.1f} ({gj['labels']['n_correct']} of {gj['n']}) |")
    if lab_rows:
        md += ["## Labels put in the prompt at inference (predicted from EEG; true labels only in `ref:oracle_label`)", "",
               "| experiment | candidate gallery | retrieval | label accuracy on the test split (%) |", "|---|---|---|---|", *lab_rows, ""]
    md += [U.sectioned_markdown(per)]
    md += ["## Paired comparisons", ""]
    comp_out = {}
    for c in comparisons or E.get("comparisons") or []:
        try:
            st = U.paired_compare(per, c["a"], c["b"], [m for m in U.TABLE_ORDER if m in per], n_boot, seed)
        except (KeyError, ValueError) as err:
            md += [f"**{c['name']}** — not computed: {err}", ""]
            continue
        comp_out[c["name"]] = st
        md += [U.paired_markdown(c["name"], st)]
    lab = per[per["label_correct"].astype(str).isin(["0", "1", "0.0", "1.0"])] if "label_correct" in per else per.iloc[0:0]
    lab = lab[~lab["system"].str.startswith("ref:image_")]      # adapters fed with picture vectors are not label-path results
    if len(lab):                                                # label systems: right vs wrong predicted label
        lab = lab.assign(experiment=lab["experiment"] + " — label " + lab["label_correct"].astype(float).map({1.0: "right", 0.0: "wrong"}))
        md += ["## Split by whether the predicted label was right", "",
               "Same captions as above, tabulated separately for test samples whose EEG-predicted label was right / wrong. For "
               "`ONLY_EEG` the label is not in the prompt; its two rows show how the same two sample groups fare without it.", "",
               U.tables_markdown(U.summarise(lab))]
    md += ["## Checks", "", f"- CLIPScore scaling: {json.dumps(scaling)}",
           "- Paired intervals resample test conditions for fixed models; they do not cover training-seed or subject variance.", ""]
    (out / "tables.md").write_text("\n".join(md))
    save_json({"tag": B["tag"], "protocol": B["protocol"], "experiments": exps, "n_test": len(cond), "comparisons": comp_out,
               "clipscore_scaling": scaling, "parts_info": info, "captions": cfg["captions"]["name"], "git": git_info(),
               "created": now_str()}, out / "summary.json")
    log.info(f"report -> {out / 'tables.md'}")
    return 0
