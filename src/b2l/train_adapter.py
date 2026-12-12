"""Stage 6: train one linear adapter per route (768-d EEG vector -> one soft-prompt vector of a frozen LLM).

    training EEG -> frozen EEG encoder + projector -> 768-d EEG vector -> linear adapter (trainable)
                 -> ONE soft-prompt vector
    sequence fed to the frozen LLM = [EEG soft prompt] + fixed instruction + reference caption (teacher forcing)
    loss = cross-entropy on the caption tokens (and the end-of-caption token) only
    gradients pass through the frozen LLM; the adapter is the only thing that is updated

Both routes use the same LLM, prompt, captions, seed (same adapter initialisation and batch order), budget and
selection rule; only the frozen EEG model differs. Only the training and validation splits are read.

Written per route ($B2L_ROOT/results/stage6/<subject>/<tag>/<name>/):
    config.yaml        full resolved config
    prompt.json        the rendered prompt, its token ids and where the EEG vector sits
    train.log          text log
    steps.csv          one row per optimizer step: lr, loss, token accuracy, gradient norm, soft-prompt length
    metrics.csv        one row per evaluation (step 0 = before training): validation / control / train-subset losses
    samples.jsonl      captions generated for a fixed set of validation samples at every evaluation
    val_captions.csv   best adapter, every validation sample: reference, generated caption (real and shuffled EEG),
                       per-token loss, object hit, word overlap
    summary.json       best evaluation, stop reason, baselines, controls, provenance
and for the tag: adapters.json (what stage 7 loads) and comparison.md.
Checkpoints ($B2L_ROOT/checkpoints/stage6/<subject>/<tag>/<name>/): adapter_best.pt, adapter_last.pt
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .adapter_report import comparison_markdown
from .caption_utils import (INSTRUCTION, caption_stats, concept_derangement, mentions_concept, postprocess_caption,
                            split_at_placeholder, unigram_f1)
from .config import dump_config
from .data.captions import caption_paths, load_captions_checked
from .data.datasets import load_alignment_data
from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype
from .models import EEGAligner, LinearAdapter
from .training_utils import EarlyStopper, lr_factor
from .utils import get_logger, git_info, now_str, save_json, set_seed, sha256_file

PLACEHOLDER = "<<EEG>>"


# ----------------------------------------------------------------------------------------------------------
# prompt and caption tokens
# ----------------------------------------------------------------------------------------------------------
def build_prompt(tok, pcfg: dict) -> dict:
    """Render the fixed prompt once and split it at the position of the EEG soft prompt."""
    instruction = pcfg.get("instruction") or INSTRUCTION
    if pcfg.get("use_chat_template", True) and getattr(tok, "chat_template", None):
        msgs = [{"role": "system", "content": pcfg["system"]}] if pcfg.get("system") else []
        msgs.append({"role": "user", "content": PLACEHOLDER + instruction})
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        mode = "chat_template"
    else:
        rendered, mode = PLACEHOLDER + instruction + "\n", "plain"
    pre, post = split_at_placeholder(rendered, PLACEHOLDER)

    def ids(text: str) -> list[int]:
        return [int(i) for i in tok(text, add_special_tokens=False)["input_ids"]] if text else []

    end_token = pcfg.get("end_token") or tok.eos_token
    if end_token is None:
        raise ValueError("the tokenizer has no eos token; set adapter.prompt.end_token")
    end_id = tok.convert_tokens_to_ids(end_token)
    if end_id is None or (tok.unk_token_id is not None and end_id == tok.unk_token_id and end_token != tok.unk_token):
        raise ValueError(f"end token {end_token!r} is not in the tokenizer vocabulary")
    pre_ids, post_ids = ids(pre), ids(post)
    return {"mode": mode, "instruction": instruction, "rendered": rendered, "placeholder": PLACEHOLDER,
            "pre_text": pre, "post_text": post, "pre_ids": pre_ids, "post_ids": post_ids,
            "pre_tokens": tok.convert_ids_to_tokens(pre_ids), "post_tokens": tok.convert_ids_to_tokens(post_ids),
            "soft_prompt_position": len(pre_ids), "n_soft_tokens": 1,
            "end_token": end_token, "end_id": int(end_id)}


def tokenize_captions(tok, captions: list[str], end_id: int, max_tokens: int):
    """-> (ids (N, L) padded with end_id, lengths (N,), number of truncated captions). Each row ends with end_id."""
    enc = tok(list(captions), add_special_tokens=False)["input_ids"]
    rows, n_trunc = [], 0
    for ids in enc:
        ids = [int(i) for i in ids]
        if len(ids) > max_tokens - 1:
            ids, n_trunc = ids[: max_tokens - 1], n_trunc + 1
        rows.append(ids + [end_id])
    lens = np.array([len(r) for r in rows], dtype=np.int64)
    mat = np.full((len(rows), int(lens.max())), end_id, dtype=np.int64)
    for i, r in enumerate(rows):
        mat[i, : len(r)] = r
    return torch.from_numpy(mat), torch.from_numpy(lens), n_trunc


# ----------------------------------------------------------------------------------------------------------
# frozen LLM wrapper
# ----------------------------------------------------------------------------------------------------------
class CaptionLM:
    """The frozen LLM with the fixed prompt: caption-token losses and greedy generation from a soft prompt."""

    def __init__(self, llm, tok, prompt: dict, dev: torch.device):
        self.llm, self.tok, self.dev = llm, tok, dev
        self.emb = llm.get_input_embeddings()
        self.dtype = self.emb.weight.dtype
        self.hidden = int(self.emb.weight.shape[1])
        with torch.no_grad():
            self.pre = self.emb(torch.tensor(prompt["pre_ids"], dtype=torch.long, device=dev)).unsqueeze(0)
            self.post = self.emb(torch.tensor(prompt["post_ids"], dtype=torch.long, device=dev)).unsqueeze(0)
        self.end_id = int(prompt["end_id"])
        self.pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else self.end_id

    def _context(self, soft: torch.Tensor | None, batch: int) -> list[torch.Tensor]:
        parts = [self.pre.expand(batch, -1, -1)]
        if soft is not None:
            s = soft.to(self.dtype)
            parts.append(s.unsqueeze(1) if s.dim() == 2 else s)     # one soft-prompt position, or k of them
        parts.append(self.post.expand(batch, -1, -1))
        return parts

    def nll(self, soft: torch.Tensor | None, cap_ids: torch.Tensor, cap_len: torch.Tensor):
        """Teacher-forced pass. Returns, for the caption tokens only: per-token negative log-likelihood,
        the batch row of each token, and whether the most likely token was the reference token."""
        B, L = cap_ids.shape[0], int(cap_len.max())
        ids = cap_ids[:, :L]
        with torch.no_grad():
            cap_emb = self.emb(ids)
        x = torch.cat(self._context(soft, B) + [cap_emb], dim=1)
        n_ctx = x.shape[1] - L
        mask = torch.arange(L, device=ids.device)[None, :] < cap_len[:, None]            # real caption tokens
        attn = torch.cat([torch.ones(B, n_ctx, dtype=torch.long, device=ids.device), mask.long()], dim=1)
        logits = self.llm(inputs_embeds=x, attention_mask=attn, use_cache=False).logits
        pred = logits[:, n_ctx - 1: n_ctx - 1 + L][mask].float()      # position t predicts token t + 1
        tgt = ids[mask]
        nll = F.cross_entropy(pred, tgt, reduction="none")
        rows = torch.arange(B, device=ids.device)[:, None].expand(B, L)[mask]
        return nll, rows, pred.argmax(-1) == tgt

    @torch.no_grad()
    def generate(self, soft: torch.Tensor, max_new_tokens: int) -> list[str]:
        """Greedy caption from [prompt with soft prompt]; no reference caption is given."""
        x = torch.cat(self._context(soft, soft.shape[0]), dim=1)
        attn = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        out = self.llm.generate(inputs_embeds=x, attention_mask=attn, max_new_tokens=int(max_new_tokens),
                                do_sample=False, repetition_penalty=1.0, eos_token_id=self.end_id,
                                pad_token_id=self.pad_id)
        return [postprocess_caption(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]


    @torch.no_grad()
    def greedy_decode(self, soft: torch.Tensor, max_new_tokens: int):
        """The generation loop written out: predict the next token, stop at the end token or at the length
        limit, otherwise append the token to the context and predict again.

        Returns per row: generated token ids (without the end token), the stop reason ("end_token" or
        "length_limit") and the log-probability of every generated token (including the end token if reached).
        """
        B = soft.shape[0]
        x = torch.cat(self._context(soft, B), dim=1)                       # [prompt with the EEG soft prompt]
        attn = torch.ones(B, x.shape[1], dtype=torch.long, device=x.device)
        pad_emb = self.emb(torch.tensor([self.pad_id], device=x.device))
        done = torch.zeros(B, dtype=torch.bool, device=x.device)
        tokens: list[list[int]] = [[] for _ in range(B)]
        logps: list[list[float]] = [[] for _ in range(B)]
        reasons = ["length_limit"] * B
        for step in range(int(max_new_tokens)):
            logits = self.llm(inputs_embeds=x, attention_mask=attn, use_cache=False).logits
            logp = F.log_softmax(logits[:, -1].float(), dim=-1)            # unfinished rows have no padding
            nxt = logp.argmax(-1)
            lp = logp.gather(1, nxt[:, None]).squeeze(1)
            for b in range(B):
                if done[b]:
                    continue
                logps[b].append(float(lp[b]))
                if int(nxt[b]) == self.end_id:                             # end token -> this caption is complete
                    done[b] = True
                    reasons[b] = "end_token"
                else:
                    tokens[b].append(int(nxt[b]))
            if bool(done.all()) or step == int(max_new_tokens) - 1:
                break
            nxt_emb = self.emb(nxt)                                        # add the new token to the context
            nxt_emb[done] = pad_emb.to(nxt_emb.dtype)
            x = torch.cat([x, nxt_emb[:, None]], dim=1)
            attn = torch.cat([attn, (~done).long()[:, None]], dim=1)       # finished rows only get masked padding
        return tokens, reasons, logps

    def decode_text(self, tokens: list[list[int]]) -> list[str]:
        return [postprocess_caption(self.tok.decode(t, skip_special_tokens=True)) for t in tokens]


@torch.no_grad()
def eval_loss(lm: CaptionLM, adapter, z: torch.Tensor | None, cap_ids, cap_len, batch_size: int):
    """Token-averaged caption loss over a fixed set. z=None -> prompt without any EEG position.
    Returns ({loss, ppl, tok_acc}, per-sample summed nll (N,))."""
    N = cap_ids.shape[0]
    per = torch.zeros(N, device=cap_ids.device, dtype=torch.float32)
    n_correct = 0
    for s in range(0, N, batch_size):
        soft = adapter(z[s: s + batch_size]) if z is not None else None
        nll, rows, corr = lm.nll(soft, cap_ids[s: s + batch_size], cap_len[s: s + batch_size])
        per.index_add_(0, rows + s, nll)
        n_correct += int(corr.sum())
    n_tok = int(cap_len.sum())
    loss = float(per.sum()) / n_tok
    return {"loss": loss, "ppl": math.exp(min(loss, 50.0)), "tok_acc": n_correct / n_tok}, per


@torch.no_grad()
def generate_all(lm: CaptionLM, adapter, z: torch.Tensor, max_new_tokens: int, batch_size: int) -> list[str]:
    out: list[str] = []
    for s in range(0, z.shape[0], batch_size):
        out += lm.generate(adapter(z[s: s + batch_size]), max_new_tokens)
    return out


@torch.no_grad()
def eeg_vectors(model: EEGAligner, eeg: np.ndarray, dev: torch.device, batch_size: int = 512) -> torch.Tensor:
    """Frozen EEG encoder + projector in eval mode -> unit-norm 768-d vectors (float32, on `dev`)."""
    model.eval()
    outs = [model.embed(torch.from_numpy(np.ascontiguousarray(eeg[s: s + batch_size], dtype=np.float32)).to(dev)).float()
            for s in range(0, len(eeg), batch_size)]
    return torch.cat(outs)


# ----------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------
def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _llm_fingerprint(llm) -> float:
    """Cheap checksum of the LLM weights (first and last parameter tensors) to show they did not change."""
    ps = list(llm.parameters())
    with torch.no_grad():
        return float(ps[0].reshape(-1)[:100000].double().sum() + ps[-1].reshape(-1)[:100000].double().sum())


def _soft_stats(adapter, z: torch.Tensor) -> dict:
    with torch.no_grad():
        s = adapter(z)
        N = s.shape[0]
        n = s.reshape(N, -1, adapter.out_dim).norm(dim=-1)              # length of every soft-prompt vector
        u = F.normalize(s.reshape(N, -1), dim=-1)
        pair = float(((u @ u.T).sum() - N) / max(1, N * (N - 1)))
    return {"soft_norm_mean": float(n.mean()), "soft_norm_std": float(n.std()), "soft_pair_cos": pair}


# ----------------------------------------------------------------------------------------------------------
# one route
# ----------------------------------------------------------------------------------------------------------
def train_route(route: str, sel: dict, cfg: dict, lm: CaptionLM, pack: dict, out: Path, ck_dir: Path,
                vectors: tuple | None = None, init: dict | None = None) -> dict:
    """Train one adapter. By default the input vectors come from the route's frozen EEG model.

    vectors=(train, val): use these unit-length vectors instead (the image-vector stage).
    init={"name", "state", "sha256"}: start from an already trained adapter (the one taught on image vectors)
    instead of a fresh one; everything else is unchanged.
    """
    A, T, E = cfg["adapter"], cfg["adapter"]["train"], cfg["adapter"]["eval"]
    name, dev, seed = sel["name"], lm.dev, int(cfg["experiment"]["seed"])
    out.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"stage6_{name}", out / "train.log")
    dump_config(cfg, out / "config.yaml")
    save_json(pack["prompt"], out / "prompt.json")

    split = pack["split_meta"]
    if vectors is None:
        # ---- frozen EEG model -> fixed 768-d vectors (eval mode, no gradient) ----
        ckpt_path = Path(sel["checkpoint_best"])
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        ccfg = ckpt["config"]
        if ccfg["prepare"] != cfg["prepare"]:
            raise ValueError(f"{name}: EEG checkpoint was trained with prepare={ccfg['prepare']}, stage 6 uses {cfg['prepare']}")
        ck_split = ckpt.get("split") or {}
        for k in ("train_hash", "val_hash"):
            if k in ck_split and k in split and ck_split[k] != split[k]:
                raise ValueError(f"{name}: EEG checkpoint used a different train/val split ({k})")
        eeg_model = EEGAligner.from_config(ccfg["model"]).to(dev)
        eeg_model.load_state_dict(ckpt["model"])
        z_tr = eeg_vectors(eeg_model, pack["eeg_train"], dev)
        z_va = eeg_vectors(eeg_model, pack["eeg_val"], dev)
        del eeg_model
        src = {"source": "eeg", "eeg_checkpoint": str(ckpt_path), "eeg_checkpoint_sha256": pack["eeg_sha"][name],
               "eeg_checkpoint_epoch": int(ckpt["epoch"])}
        src_text = f"EEG checkpoint {ckpt_path} (epoch {ckpt['epoch']})"
    else:
        # ---- image-vector stage: the CLIP vector of the picture itself takes the place of the EEG vector ----
        z_tr, z_va = vectors
        src = {"source": "image", "eeg_checkpoint": None, "eeg_checkpoint_sha256": None, "eeg_checkpoint_epoch": None,
               "image_features": cfg["features"]["name"]}
        src_text = f"CLIP image vectors ({cfg['features']['name']}, unit length)"
    z_dev = None
    if pack.get("hold_rows") is not None:                               # concepts kept out of adapter training
        z_dev, z_tr = z_tr[pack["hold_rows"]], z_tr[pack["keep_rows"]]
    z_mean = F.normalize(z_tr.mean(0, keepdim=True), dim=-1)            # "average vector" control input
    cap_tr, len_tr, cap_va, len_va = pack["cap_tr"], pack["len_tr"], pack["cap_va"], pack["len_va"]
    n_tr, n_va = z_tr.shape[0], z_va.shape[0]
    log.info(f"{name}: {src_text}; z_train {tuple(z_tr.shape)} z_val {tuple(z_va.shape)}; "
             f"mean pairwise cos of val vectors {float(((z_va @ z_va.T).sum() - n_va) / (n_va * (n_va - 1))):.3f}")

    # ---- adapter (the only trainable module) ----
    set_seed(seed)                                                       # same initial adapter for every route
    adapter = LinearAdapter(z_tr.shape[1], lm.hidden, n_tokens=int(A.get("n_soft_tokens", 1) or 1)).to(dev)
    init_scale = None
    if init is not None:                                                 # start from the image-taught adapter
        adapter.load_state_dict(init["state"])
    elif T.get("init_match_embed_norm", True):
        init_scale = adapter.match_norm(z_tr[:2048], pack["embed_norm_median"])
    n_params = sum(p.numel() for p in adapter.parameters())
    opt = torch.optim.AdamW(adapter.parameters(), lr=float(T["lr"]), betas=tuple(T["betas"]),
                            weight_decay=float(T["weight_decay"]))
    bs, epochs = int(T["batch_size"]), int(T["epochs"])
    spe = n_tr // bs
    total = epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(
        s, total, int(T["warmup_steps"]), float(T["min_lr_ratio"]), T["lr_schedule"]))
    eval_every = int(T.get("eval_every_steps") or 0) or spe
    select_by = T.get("select_by", "val_loss")
    es = T.get("early_stop", {})
    stopper = EarlyStopper("min", int(es.get("patience", 0)), int(es.get("min_evals", 0)), float(es.get("min_delta", 0.0)))
    clip = float(T.get("grad_clip") or 0.0)
    ebs, max_new = int(E["batch_size"]), int(E["max_new_tokens"])
    log.info(f"{name}: adapter {adapter.in_dim} -> {adapter.n_tokens} x {adapter.out_dim} ({n_params:,} trainable parameters), init scale "
             f"{init_scale}; {epochs} epochs x {spe} steps (batch {bs}), lr {T['lr']}, eval every {eval_every} steps")

    perm_va = pack["perm_va"]
    sample_idx, trsub_idx = pack["sample_idx"], pack["trsub_idx"]
    concepts_va, refs_va, cond_va = pack["concepts_va"], pack["refs_va"], pack["cond_va"]
    fp_before = _llm_fingerprint(lm.llm)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rows_m: list[dict] = []
    rows_s: list[dict] = []
    recent: list[float] = []
    samples_path = out / "samples.jsonl"
    samples_path.write_text("")
    state = {"ev": 0}
    t_start = time.time()

    def checkpoint(m: dict, step: int) -> dict:
        return {"adapter": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                "in_dim": adapter.in_dim, "out_dim": adapter.out_dim, "n_tokens": adapter.n_tokens,
                "eval": m["eval"], "step": step,
                "epoch": m["epoch"], "metrics": m, "route": route, "name": name, "tag": A["tag"],
                "llm": A["llm"]["name"], "prompt": pack["prompt"], **src,
                "init_from": None if init is None else {"name": init["name"], "sha256": init["sha256"]},
                "captions": pack["captions_info"],
                "seed": seed, "select_by": select_by, "split": split, "config": cfg, "git": git_info()}

    def do_eval(step: int) -> tuple[bool, bool]:
        adapter.eval()
        ev = state["ev"]
        m = {"eval": ev, "step": step, "epoch": round(step / spe, 4), "lr": opt.param_groups[0]["lr"],
             "train_loss": float(np.mean(recent)) if recent else float("nan"),
             "time_s": round(time.time() - t_start, 1)}
        recent.clear()
        r, _ = eval_loss(lm, adapter, z_va, cap_va, len_va, ebs)
        rs, _ = eval_loss(lm, adapter, z_va[perm_va], cap_va, len_va, ebs)
        rm, _ = eval_loss(lm, adapter, z_mean.expand(n_va, -1), cap_va, len_va, ebs)
        rt, _ = eval_loss(lm, adapter, z_tr[trsub_idx], cap_tr[trsub_idx], len_tr[trsub_idx], ebs)
        m.update({"val_loss": r["loss"], "val_ppl": r["ppl"], "val_tok_acc": r["tok_acc"],
                  "val_loss_shuffled": rs["loss"], "val_tok_acc_shuffled": rs["tok_acc"],
                  "val_loss_meanvec": rm["loss"], "val_gap_shuffled": rs["loss"] - r["loss"],
                  "val_gap_meanvec": rm["loss"] - r["loss"],
                  "trsub_loss": rt["loss"], "trsub_tok_acc": rt["tok_acc"],
                  "gen_gap": r["loss"] - rt["loss"]})
        if z_dev is not None:                                     # pictures of concepts the adapter never trains on
            rd, _ = eval_loss(lm, adapter, z_dev, pack["cap_dev"], pack["len_dev"], ebs)
            m.update({"dev_loss": rd["loss"], "dev_tok_acc": rd["tok_acc"]})
        m.update(_soft_stats(adapter, z_va))
        gens = lm.generate(adapter(z_va[sample_idx]), max_new)
        hits = [mentions_concept(g, concepts_va[i]) for g, i in zip(gens, sample_idx.tolist())]
        m["sample_object_rate"] = float(np.mean(hits))
        with open(samples_path, "a") as f:
            for g, i in zip(gens, sample_idx.tolist()):
                f.write(json.dumps({"eval": ev, "step": step, "cond_idx": int(cond_va[i]), "concept": concepts_va[i],
                                    "reference": refs_va[i], "generated": g}, ensure_ascii=False) + "\n")
        improved, stop = stopper.update(ev, m[select_by])
        m["is_best"] = int(improved)
        rows_m.append(m)
        ck = checkpoint(m, step)
        if improved:
            _atomic_save(ck, ck_dir / "adapter_best.pt")          # on disk before anything else happens
        _atomic_save({**ck, "optimizer": opt.state_dict(), "scheduler": sched.state_dict()}, ck_dir / "adapter_last.pt")
        _write_csv(out / "metrics.csv", rows_m)
        _write_csv(out / "steps.csv", rows_s)
        log.info(f"{name} eval {ev:2d} step {step:5d} (epoch {m['epoch']:.2f}) | train {m['train_loss']:.4f} | val {m['val_loss']:.4f} "
                 f"(shuffled {m['val_loss_shuffled']:.4f}, mean-vec {m['val_loss_meanvec']:.4f}) | tok acc {m['val_tok_acc']:.3f} | "
                 + (f"dev (unseen concepts) {m['dev_loss']:.4f} | " if z_dev is not None else "") +
                 f"soft norm {m['soft_norm_mean']:.2f} | {'BEST' if improved else f'no gain x{stopper.bad_epochs}'} | {gens[0]!r}")
        state["ev"] = ev + 1
        return improved, stop

    init_report = None
    if init is not None:                                          # what the image-taught adapter does with these vectors as is
        r0, _ = eval_loss(lm, adapter, z_va, cap_va, len_va, ebs)
        rs0, _ = eval_loss(lm, adapter, z_va[perm_va], cap_va, len_va, ebs)
        g0 = generate_all(lm, adapter, z_va, max_new, ebs)
        g0s = generate_all(lm, adapter, z_va[perm_va], max_new, ebs)
        init_report = {"from": init["name"], "from_sha256": init["sha256"], "val_loss": r0["loss"],
                       "val_loss_shuffled": rs0["loss"], "generation": caption_stats(g0, concepts_va),
                       "generation_shuffled": caption_stats(g0s, concepts_va)}
        log.info(f"{name}: starting from {init['name']}; before any EEG training: val loss {r0['loss']:.4f} (shuffled "
                 f"{rs0['loss']:.4f}), object named {round(init_report['generation']['object_rate'] * n_va)} of {n_va} "
                 f"(shuffled {round(init_report['generation_shuffled']['object_rate'] * n_va)}), e.g. {g0[0]!r}")
    do_eval(0)                                                    # before any update
    g = torch.Generator().manual_seed(seed)                       # same batch order for every route
    step, stop, stop_reason = 0, False, "max_epochs"
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_tr, generator=g).to(dev)
        for b in range(spe):
            idx = perm[b * bs: (b + 1) * bs]
            adapter.train()
            soft = adapter(z_tr[idx])
            nll, _, corr = lm.nll(soft, cap_tr[idx], len_tr[idx])
            loss = nll.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name}: non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), clip if clip > 0 else float("inf"))
            lr_now = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            step += 1
            recent.append(loss.item())
            rows_s.append({"step": step, "epoch": round(step / spe, 4), "lr": lr_now, "loss": loss.item(),
                           "tok_acc": float(corr.float().mean()), "grad_norm": float(gn),
                           "soft_norm": float(soft.detach().norm(dim=-1).mean()),
                           "time_s": round(time.time() - t_start, 1)})
            if step % 50 == 0:
                log.info(f"{name} step {step}/{total} loss {loss.item():.4f} lr {lr_now:.2e} grad {float(gn):.3f} "
                         f"({(time.time() - t_start) / step:.2f} s/step incl. evals)")
            if step % eval_every == 0 or step == total:
                _, stop = do_eval(step)
                if stop:
                    stop_reason = "early_stop"
                    break
        if stop:
            break
    train_seconds = time.time() - t_start
    _write_csv(out / "steps.csv", rows_s)

    # ---- best adapter: full validation report ----
    best = torch.load(ck_dir / "adapter_best.pt", map_location=dev, weights_only=False)
    adapter.load_state_dict(best["adapter"])
    adapter.eval()
    r, per = eval_loss(lm, adapter, z_va, cap_va, len_va, ebs)
    rs, per_s = eval_loss(lm, adapter, z_va[perm_va], cap_va, len_va, ebs)
    rm, per_m = eval_loss(lm, adapter, z_mean.expand(n_va, -1), cap_va, len_va, ebs)
    gen = generate_all(lm, adapter, z_va, max_new, ebs)
    gen_s = generate_all(lm, adapter, z_va[perm_va], max_new, ebs)
    gen_m = lm.generate(adapter(z_mean), max_new)[0]
    ntok = len_va.cpu().numpy()
    pv = perm_va.cpu().numpy()
    df = pd.DataFrame({
        "cond_idx": cond_va, "concept": concepts_va, "img_relpath": pack["rels_va"], "reference": refs_va,
        "generated": gen, "generated_shuffled": gen_s, "shuffled_from_cond_idx": np.asarray(cond_va)[pv],
        "n_tok": ntok, "nll_per_tok": per.cpu().numpy() / ntok, "nll_per_tok_shuffled": per_s.cpu().numpy() / ntok,
        "nll_per_tok_meanvec": per_m.cpu().numpy() / ntok,
        "object_hit": [int(mentions_concept(g_, c)) for g_, c in zip(gen, concepts_va)],
        "object_hit_shuffled": [int(mentions_concept(g_, c)) for g_, c in zip(gen_s, concepts_va)],
        "f1": [unigram_f1(g_, ref) for g_, ref in zip(gen, refs_va)],
        "f1_shuffled": [unigram_f1(g_, ref) for g_, ref in zip(gen_s, refs_va)],
    })
    if z_dev is not None:
        df["concept_heldout"] = [int(x) for x in pack["val_heldout"]]
    df.to_csv(out / "val_captions.csv", index=False)
    dev_report = None
    if z_dev is not None:
        # Held-out concepts: no picture of these concepts was used to train the adapter (like the test split).
        rd, per_d = eval_loss(lm, adapter, z_dev, pack["cap_dev"], pack["len_dev"], ebs)
        gi = pack["dev_gen_idx"]
        gl = gi.tolist()
        zg = z_dev[gi]
        gen_d = generate_all(lm, adapter, zg, max_new, ebs)
        gen_ds = generate_all(lm, adapter, zg[pack["perm_dev"]], max_new, ebs)
        cd = [pack["concepts_dev"][i] for i in gl]
        rf = [pack["refs_dev"][i] for i in gl]
        ntd = pack["len_dev"].cpu().numpy()
        pd.DataFrame({
            "cond_idx": [pack["cond_dev"][i] for i in gl], "concept": cd, "img_relpath": [pack["rels_dev"][i] for i in gl],
            "reference": rf, "generated": gen_d, "generated_shuffled": gen_ds,
            "nll_per_tok": (per_d.cpu().numpy() / ntd)[gl],
            "object_hit": [int(mentions_concept(g_, c)) for g_, c in zip(gen_d, cd)],
            "object_hit_shuffled": [int(mentions_concept(g_, c)) for g_, c in zip(gen_ds, cd)],
            "f1": [unigram_f1(g_, ref) for g_, ref in zip(gen_d, rf)],
        }).to_csv(out / "dev_captions.csv", index=False)
        seen = df[df["concept_heldout"] == 0]
        dev_report = {
            "what": "pictures of training-split concepts that were kept out of adapter training (unseen concepts, like the test split)",
            **pack["holdout_info"], "loss": rd["loss"], "tok_acc": rd["tok_acc"], "n_generated": len(gl),
            "generation": {**caption_stats(gen_d, cd), "f1_mean": float(np.mean([unigram_f1(g_, ref) for g_, ref in zip(gen_d, rf)]))},
            "generation_shuffled": caption_stats(gen_ds, cd),
            "val_seen_concepts_only": {"n": int(len(seen)), "object_rate": float(seen["object_hit"].mean()),
                                       "nll_per_tok_mean": float(seen["nll_per_tok"].mean())},
        }
    better = float((df["nll_per_tok"] < df["nll_per_tok_shuffled"]).mean())
    fp_after = _llm_fingerprint(lm.llm)
    trainable_llm = sum(p.numel() for p in lm.llm.parameters() if p.requires_grad)
    bm = best["metrics"]
    summary = {
        "name": name, "route": route, "tag": A["tag"], "subject": cfg["subject"],
        "llm": A["llm"]["name"], "llm_dtype": str(lm.dtype), "llm_hidden": lm.hidden,
        "adapter": {"in_dim": adapter.in_dim, "out_dim": adapter.out_dim, "n_tokens": adapter.n_tokens,
                    "trainable_params": n_params,
                    "init_scale": init_scale, "embed_norm_median": pack["embed_norm_median"]},
        "frozen": {"llm_trainable_params": int(trainable_llm), "llm_weights_unchanged": bool(fp_before == fp_after),
                   "eeg_model": "eval mode, vectors computed once without gradient"},
        "train": {"lr": float(T["lr"]), "batch_size": bs, "epochs_max": epochs, "steps_per_epoch": spe,
                  "steps_run": step, "epochs_run": round(step / spe, 3), "stop_reason": stop_reason,
                  "evals_run": len(rows_m), "seconds": round(train_seconds, 1),
                  "sec_per_step": round(train_seconds / max(1, step), 4),
                  "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None},
        "select_by": select_by, "best_eval": int(best["eval"]), "best_step": int(best["step"]),
        "best_epoch": float(best["epoch"]), "best_value": float(bm[select_by]),
        "validation_best": {
            "loss": r["loss"], "ppl": r["ppl"], "tok_acc": r["tok_acc"],
            "loss_shuffled_eeg": rs["loss"], "loss_mean_vector": rm["loss"], "loss_no_eeg_prompt": pack["no_eeg"]["loss"],
            "gap_shuffled": rs["loss"] - r["loss"], "gap_mean_vector": rm["loss"] - r["loss"],
            "gap_no_eeg_prompt": pack["no_eeg"]["loss"] - r["loss"],
            "frac_samples_real_better_than_shuffled": better,
            "trsub_loss": bm["trsub_loss"], "before_training_loss": rows_m[0]["val_loss"],
        },
        "dev_unseen_concepts": dev_report,
        "generation_best": {
            "real": {**caption_stats(gen, concepts_va), "f1_mean": float(df["f1"].mean())},
            "shuffled_eeg": {**caption_stats(gen_s, concepts_va), "f1_mean": float(df["f1_shuffled"].mean())},
            "mean_vector_caption": gen_m,
            "reference": caption_stats(refs_va, concepts_va),
            "decoding": f"greedy, max_new_tokens {max_new}",
        },
        **src, "eeg_tag": pack["eeg_tag"],
        "init_from": None if init is None else {"name": init["name"], "sha256": init["sha256"]},
        "before_training_with_init": init_report,
        "captions": pack["captions_info"], "prompt": {k: pack["prompt"][k] for k in ("mode", "instruction", "rendered", "end_token")},
        "n_train": n_tr, "n_val": n_va, "seed": seed, "split": split,
        "checkpoint_best": str(ck_dir / "adapter_best.pt"), "checkpoint_best_sha256": sha256_file(ck_dir / "adapter_best.pt"),
        "protocol": "training and validation splits only; the 200 test conditions are not read in stage 6",
        "torch": torch.__version__, "git": git_info(), "created": now_str(),
    }
    save_json(summary, out / "summary.json")
    log.info(f"{name}: best eval {summary['best_eval']} (step {summary['best_step']}), val loss {r['loss']:.4f} | shuffled "
             f"{rs['loss']:.4f} | mean-vec {rm['loss']:.4f} | no-EEG prompt {pack['no_eeg']['loss']:.4f} | object rate "
             f"{summary['generation_best']['real']['object_rate']:.3f} (shuffled {summary['generation_best']['shuffled_eeg']['object_rate']:.3f}) "
             f"| stop: {stop_reason} | {train_seconds / 60:.1f} min")
    if dev_report is not None:
        g_, gs_ = dev_report["generation"], dev_report["generation_shuffled"]
        log.info(f"{name}: unseen concepts ({dev_report['n_concepts']} held out, {dev_report['n_images']} pictures): loss "
                 f"{dev_report['loss']:.4f}; object named {round(g_['object_rate'] * g_['n'])} of {g_['n']} (shuffled "
                 f"{round(gs_['object_rate'] * gs_['n'])}); val, seen concepts only: object rate "
                 f"{dev_report['val_seen_concepts_only']['object_rate']:.3f}")
    return summary


# ----------------------------------------------------------------------------------------------------------
# comparison + entry point
# ----------------------------------------------------------------------------------------------------------
def run_stage6(cfg: dict, routes: list[str] | None = None, force: bool = False) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    A = cfg["adapter"]
    E, L = A["eval"], A["llm"]
    tag, subject, seed = A["tag"], cfg["subject"], int(cfg["experiment"]["seed"])
    root = Path(cfg["experiment"]["output_root"])
    eeg_tag = A.get("eeg_tag") or cfg["experiment"]["tag"]
    out_root = root / "results" / "stage6" / subject / tag
    ck_root = root / "checkpoints" / "stage6" / subject / tag
    out_root.mkdir(parents=True, exist_ok=True)
    log = get_logger("stage6", out_root / "stage6.log")

    sel_path = root / "results" / "stage4" / subject / f"selected_{eeg_tag}.json"
    if not sel_path.exists():
        log.info(f"{sel_path} not found — run scripts/stage4_select.py first")
        return 1
    selected = json.loads(sel_path.read_text())["selected"]
    routes = [r for r in (routes or A["routes"])]
    missing = [r for r in routes if r not in selected]
    if missing:
        log.info(f"routes {missing} are not in {sel_path}")
        return 1

    dev = pick_device(L.get("device", "auto"))
    dtype = torch_dtype(L["dtype"]) if dev.type == "cuda" else torch.float32

    # ---- prompt (tokenizer only: cheap, fails early) ----
    tok = AutoTokenizer.from_pretrained(L["name"])
    prompt = build_prompt(tok, A["prompt"])
    prompt["n_soft_tokens"] = int(A.get("n_soft_tokens", 1) or 1)
    log.info(f"LLM {L['name']} | prompt mode {prompt['mode']} | {prompt['n_soft_tokens']} soft-prompt position(s) | "
             f"rendered prompt: {prompt['rendered']!r}")
    log.info(f"tokens before the EEG position ({len(prompt['pre_ids'])}): {prompt['pre_tokens']}")
    log.info(f"tokens after the EEG position ({len(prompt['post_ids'])}): {prompt['post_tokens']} | end token "
             f"{prompt['end_token']!r} (id {prompt['end_id']})")

    # ---- data: training + validation only ----
    data = load_alignment_data(cfg)
    (eeg_tr, feat_tr, tr_idx), (eeg_va, feat_va, va_idx) = data["train"], data["val"]
    proc = Path(cfg["paths"]["processed_dir"])
    man = pd.read_csv(proc / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
    caps = load_captions_checked(cfg, "train", man)
    cap_file = caption_paths(cfg["paths"]["captions_dir"], cfg["captions"]["name"], "train")
    captions_info = {"name": cfg["captions"]["name"], "file": str(cap_file), "sha256": sha256_file(cap_file)}
    refs_tr, refs_va = [caps[i] for i in tr_idx], [caps[i] for i in va_idx]
    concepts_va = man["concept_name"].to_numpy()[va_idx].tolist()

    # ---- optional: keep some concepts out of adapter training (a dev set of unseen concepts, like the test split) ----
    Hc = A.get("holdout_concepts") or {}
    n_hold = int(Hc.get("n", 0) or 0)
    hold = None
    if n_hold:
        concepts_tr = man["concept_name"].to_numpy()[tr_idx]
        uniq = np.array(sorted(set(concepts_tr.tolist())))
        if n_hold >= len(uniq):
            raise ValueError(f"holdout_concepts.n={n_hold} but the training split has only {len(uniq)} concepts")
        held = sorted(np.random.default_rng(int(Hc.get("seed", seed))).choice(uniq, size=n_hold, replace=False).tolist())
        is_held = np.isin(concepts_tr, held)
        hold_rows, keep_rows = np.flatnonzero(is_held), np.flatnonzero(~is_held)
        cdev = concepts_tr[hold_rows].tolist()
        per, count, gen_idx = int(Hc.get("gen_per_concept", 2)), {}, []
        for j, c in enumerate(cdev):                           # the first `per` pictures of every held-out concept
            if count.get(c, 0) < per:
                gen_idx.append(j)
                count[c] = count.get(c, 0) + 1
        perm_dev, _ = concept_derangement([cdev[j] for j in gen_idx], int(E.get("control_seed", seed)))
        cond_tr, rels_tr = man["cond_idx"].to_numpy()[tr_idx], man["img_relpath"].to_numpy()[tr_idx]
        hold = {"hold_rows": hold_rows, "keep_rows": keep_rows, "gen_idx": np.asarray(gen_idx), "perm_dev": np.asarray(perm_dev),
                "concepts_dev": cdev, "refs_dev": [refs_tr[i] for i in hold_rows], "cond_dev": cond_tr[hold_rows].tolist(),
                "rels_dev": rels_tr[hold_rows].tolist(), "val_heldout": [c in set(held) for c in concepts_va],
                "info": {"n_concepts": n_hold, "seed": int(Hc.get("seed", seed)), "n_images": int(len(hold_rows)),
                         "n_train_left": int(len(keep_rows)), "n_val_pictures_of_heldout_concepts":
                             int(sum(c in set(held) for c in concepts_va)), "concepts": held}}
        refs_tr = [refs_tr[i] for i in keep_rows]
        log.info(f"held-out concepts: {n_hold} (seed {hold['info']['seed']}) -> {len(hold_rows)} training pictures set aside as "
                 f"the unseen-concept dev set, {len(keep_rows)} left for training; {hold['info']['n_val_pictures_of_heldout_concepts']} "
                 f"of the {len(va_idx)} validation pictures show a held-out concept; e.g. {held[:5]}")
    max_tok = int(A["prompt"]["max_caption_tokens"])
    cap_tr, len_tr, trunc_tr = tokenize_captions(tok, refs_tr, prompt["end_id"], max_tok)
    cap_va, len_va, trunc_va = tokenize_captions(tok, refs_va, prompt["end_id"], max_tok)
    captions_info.update({"train_tokens_mean": float(len_tr.float().mean()), "train_tokens_max": int(len_tr.max()),
                          "val_tokens_mean": float(len_va.float().mean()), "n_truncated_train": trunc_tr,
                          "n_truncated_val": trunc_va})
    log.info(f"captions {cap_file.name}: train {len(refs_tr)} (mean {captions_info['train_tokens_mean']:.1f} tokens incl. end, "
             f"max {captions_info['train_tokens_max']}, truncated {trunc_tr}), val {len(refs_va)} (truncated {trunc_va})")
    log.info(f"example: {concepts_va[0]} -> {refs_va[0]!r}")

    perm, n_same = concept_derangement(concepts_va, int(E.get("control_seed", seed)))
    n_va, n_tr = len(va_idx), len(refs_tr)
    sample_idx = np.unique(np.linspace(0, n_va - 1, min(int(E["n_samples"]), n_va)).astype(int))
    trsub_idx = np.unique(np.linspace(0, n_tr - 1, min(int(E["train_eval_size"]), n_tr)).astype(int))

    # ---- frozen LLM ----
    t0 = time.time()
    llm = from_pretrained_dtype(AutoModelForCausalLM, L["name"], dtype).to(dev)
    llm.requires_grad_(False)
    llm.eval()
    lm = CaptionLM(llm, tok, prompt, dev)
    with torch.no_grad():
        w = lm.emb.weight
        norms = torch.cat([w[i: i + 20000].float().norm(dim=-1) for i in range(0, w.shape[0], 20000)])
    embed_norm_median = float(norms.median())
    log.info(f"LLM loaded in {time.time() - t0:.0f}s on {dev} ({lm.dtype}); input dim {lm.hidden}; vocabulary {w.shape[0]}; "
             f"token-embedding length median {embed_norm_median:.4f} mean {float(norms.mean()):.4f}; all parameters frozen")

    pack = {
        "prompt": prompt, "eeg_tag": eeg_tag, "split_meta": data["split_meta"], "captions_info": captions_info,
        "eeg_train": eeg_tr, "eeg_val": eeg_va,
        "cap_tr": cap_tr.to(dev), "len_tr": len_tr.to(dev), "cap_va": cap_va.to(dev), "len_va": len_va.to(dev),
        "perm_va": torch.from_numpy(np.asarray(perm)).to(dev), "sample_idx": torch.from_numpy(sample_idx).to(dev),
        "trsub_idx": torch.from_numpy(trsub_idx).to(dev),
        "concepts_va": concepts_va, "refs_va": refs_va, "cond_va": man["cond_idx"].to_numpy()[va_idx].tolist(),
        "rels_va": man["img_relpath"].to_numpy()[va_idx].tolist(),
        "embed_norm_median": embed_norm_median,
        "eeg_sha": {selected[r]["name"]: sha256_file(selected[r]["checkpoint_best"]) for r in routes},
    }
    if hold is not None:
        cap_dev, len_dev, _ = tokenize_captions(tok, hold["refs_dev"], prompt["end_id"], max_tok)
        pack.update({"hold_rows": torch.from_numpy(hold["hold_rows"]).to(dev), "keep_rows": torch.from_numpy(hold["keep_rows"]).to(dev),
                     "cap_dev": cap_dev.to(dev), "len_dev": len_dev.to(dev),
                     "dev_gen_idx": torch.from_numpy(hold["gen_idx"]).to(dev), "perm_dev": torch.from_numpy(hold["perm_dev"]).to(dev),
                     "concepts_dev": hold["concepts_dev"], "refs_dev": hold["refs_dev"], "cond_dev": hold["cond_dev"],
                     "rels_dev": hold["rels_dev"], "val_heldout": hold["val_heldout"], "holdout_info": hold["info"]})
    no_eeg, _ = eval_loss(lm, None, None, pack["cap_va"], pack["len_va"], int(E["batch_size"]))
    pack["no_eeg"] = no_eeg
    log.info(f"baseline, instruction only (no EEG position): val loss {no_eeg['loss']:.4f}, token acc {no_eeg['tok_acc']:.3f}; "
             f"shuffled-EEG control: {n_same} of {n_va} pairs share a concept")

    summaries = {}
    init = None
    if (A.get("image_pretrain") or {}).get("enabled", False):
        # Image-vector stage (as in Thought2Text): first teach ONE adapter to turn the CLIP vector of the picture
        # into a caption, with the same recipe; every route then starts its EEG training from that adapter.
        iname = f"image_{cfg['features']['name']}"
        done = out_root / iname / "summary.json"
        if done.exists() and not force:
            log.info(f"{iname}: summary.json exists -> kept (use --force to retrain)")
            summaries[iname] = json.loads(done.read_text())
        else:
            img_tr = F.normalize(torch.from_numpy(np.ascontiguousarray(feat_tr)).float(), dim=-1).to(dev)
            img_va = F.normalize(torch.from_numpy(np.ascontiguousarray(feat_va)).float(), dim=-1).to(dev)
            summaries[iname] = train_route("image", {"name": iname}, cfg, lm, pack, out_root / iname, ck_root / iname,
                                           vectors=(img_tr, img_va))
        s_img = summaries[iname]
        init = {"name": iname, "sha256": s_img["checkpoint_best_sha256"],
                "state": torch.load(s_img["checkpoint_best"], map_location=dev, weights_only=False)["adapter"]}
    for route in routes:
        sel = selected[route]
        name = sel["name"]
        done = out_root / name / "summary.json"
        if done.exists() and not force:
            log.info(f"{name}: summary.json exists -> kept (use --force to retrain)")
            summaries[name] = json.loads(done.read_text())
            continue
        summaries[name] = train_route(route, sel, cfg, lm, pack, out_root / name, ck_root / name, init=init)

    md = comparison_markdown(tag, subject, summaries, no_eeg)
    (out_root / "comparison.md").write_text(md)
    save_json({"tag": tag, "subject": subject, "llm": L["name"], "eeg_tag": eeg_tag, "captions": captions_info,
               "prompt": prompt, "n_soft_tokens": prompt["n_soft_tokens"],
               "holdout_concepts": None if hold is None else hold["info"], "select_by": A["train"].get("select_by", "val_loss"),
               "baseline_no_eeg_prompt": no_eeg,
               "adapters": {s["route"]: {"name": n, "checkpoint_best": s["checkpoint_best"],
                                         "checkpoint_best_sha256": s["checkpoint_best_sha256"],
                                         "best_step": s["best_step"], "val_loss": s["validation_best"]["loss"],
                                         "eeg_checkpoint": s["eeg_checkpoint"]}
                            for n, s in summaries.items() if s.get("source", "eeg") == "eeg"},
               "image_adapter": next(({"name": n, "checkpoint_best": s["checkpoint_best"],
                                       "checkpoint_best_sha256": s["checkpoint_best_sha256"], "best_step": s["best_step"],
                                       "val_loss": s["validation_best"]["loss"], "route": "image", "source": "image"}
                                      for n, s in summaries.items() if s.get("source") == "image"), None),
               "note": "Adapters chosen on the validation split only; the 200 test conditions were not used.",
               "created": now_str()}, out_root / "adapters.json")
    log.info("\n" + md)
    log.info(f"files -> {out_root}")
    return 0
