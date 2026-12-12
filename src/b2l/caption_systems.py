"""M5 under the unified protocol: caption adapters on cached vectors, with or without an object label.

One trainer and one generator cover every caption system of the protocol:

    image pre-training      picture vector  -> adapter -> soft tokens -> frozen LLM     (Thought2Text stage 2)
    EEG adaptation          EEG vector      -> the same adapter, trained further        (Thought2Text stage 3)
    frozen picture adapter  EEG vector      -> picture-trained adapter, no EEG training (improvement B)
    label variants          the prompt additionally carries an object label             (Thought2Text ALL)

Sequence given to the frozen LLM (chat template of the LLM around the user turn):

    [left prompt tokens] [k soft tokens] [right prompt tokens: optional label + instruction + assistant header]
    [reference caption tokens + end token]          <- training / reference NLL only

The loss is the cross-entropy on the reference caption tokens and the end token. Prompt tokens, soft tokens
and padding carry no loss. Rows whose label differs in length are padded on the LEFT with attention 0, so
the last prompt position is aligned across the batch.

Two different negative log-likelihoods are kept apart everywhere:
    ref_nll   teacher-forced NLL of the REFERENCE caption given the input (needs the reference; diagnostic)
    gen_nll   NLL of the caption the model itself generated (greedy), from the generation loop

Vectors are unit length and come from a vector cache (see vectors.py). Nothing here reads raw EEG.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .caption_utils import INSTRUCTION, concept_derangement, mentions_concept, postprocess_caption, unigram_f1
from .label_path import GROUND_TRUTH, LabelSet, assert_no_ground_truth, label_correct, user_content
from .models import LinearAdapter
from .training_utils import EarlyStopper, lr_factor
from .utils import git_info, now_str, save_json

SOFT = "<<EEG>>"

# Per-sample output of generation. Evaluation adds metric columns; it never changes these.
GEN_COLUMNS = ["protocol", "tag", "experiment", "system", "split", "sample_id", "concept", "candidate_raw", "candidate",
               "n_tokens", "stop_reason", "gen_nll", "label_pred", "label_correct", "label_source", "soft_input",
               "paper_ablation", "uses_ground_truth", "uses_test_image"]


# ----------------------------------------------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------------------------------------------
class PromptBuilder:
    """Renders the prompt once per distinct label and splits it at the soft-token position."""

    def __init__(self, tok, pcfg: dict):
        self.tok, self.pcfg = tok, pcfg
        self.instruction = pcfg.get("instruction") or INSTRUCTION
        self.template = pcfg.get("label_template") or "{soft} {label} {instruction}"
        self.chat = bool(pcfg.get("use_chat_template", True) and getattr(tok, "chat_template", None))
        end_token = pcfg.get("end_token") or tok.eos_token
        if end_token is None:
            raise ValueError("the tokenizer has no eos token; set prompt.end_token")
        self.end_token = end_token
        self.end_id = int(tok.convert_tokens_to_ids(end_token))
        self._cache: dict[tuple, tuple[list[int], list[int], str]] = {}

    def _ids(self, text: str) -> list[int]:
        return [int(i) for i in self.tok(text, add_special_tokens=False)["input_ids"]] if text else []

    def parts(self, label: str | None, with_soft: bool) -> tuple[list[int], list[int], str]:
        """(token ids left of the soft tokens, token ids right of them, rendered text). Without soft tokens
        the whole prompt is returned as the right part."""
        key = (label, bool(with_soft))
        if key not in self._cache:
            content = user_content(self.instruction, label, with_soft, SOFT, self.template)
            if self.chat:
                msgs = [{"role": "system", "content": self.pcfg["system"]}] if self.pcfg.get("system") else []
                msgs.append({"role": "user", "content": content})
                rendered = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                rendered = content + "\n"
            if with_soft:
                if rendered.count(SOFT) != 1:
                    raise ValueError(f"soft-token placeholder must occur exactly once in {rendered!r}")
                pre, post = rendered.split(SOFT)
                self._cache[key] = (self._ids(pre), self._ids(post), rendered)
            else:
                self._cache[key] = ([], self._ids(rendered), rendered)
        return self._cache[key]

    def batch(self, labels: list[str | None], with_soft: bool) -> tuple[list[list[int]], list[list[int]]]:
        got = [self.parts(lab, with_soft) for lab in labels]
        return [g[0] for g in got], [g[1] for g in got]

    def describe(self, label: str | None, with_soft: bool) -> dict:
        left, right, rendered = self.parts(label, with_soft)
        return {"rendered": rendered, "n_left": len(left), "n_right": len(right),
                "left_tokens": self.tok.convert_ids_to_tokens(left), "right_tokens": self.tok.convert_ids_to_tokens(right)}


class PromptLM:
    """The frozen LLM: reference-caption loss and greedy generation for per-sample prompts."""

    def __init__(self, llm, tok, dev: torch.device, end_id: int):
        self.llm, self.tok, self.dev = llm, tok, dev
        self.emb = llm.get_input_embeddings()
        self.dtype = self.emb.weight.dtype
        self.hidden = int(self.emb.weight.shape[1])
        self.end_id = int(end_id)
        pad = getattr(tok, "pad_token_id", None)
        self.pad_id = int(pad) if pad is not None else self.end_id
        import inspect
        try:
            params = inspect.signature(llm.forward).parameters
        except (TypeError, ValueError):
            params = {}
        self.explicit_positions = "position_ids" in params      # every transformers causal LM; False only for test doubles

    @staticmethod
    def positions(attn: torch.Tensor) -> torch.Tensor:
        """Position of every token counted over the REAL tokens of its row: the first real token of a
        left-padded row is at position 0, exactly as when the row is run alone. Without this a padded row would
        start at position `padding length` - a different input for a model with absolute positions, and
        different rounding for a rotary one. Masked positions get the position of the last real token before
        them (never attended to)."""
        return (attn.cumsum(dim=-1) - 1).clamp(min=0)

    def _forward(self, x: torch.Tensor, attn: torch.Tensor, pos: torch.Tensor | None = None, **kw):
        if self.explicit_positions:
            kw["position_ids"] = self.positions(attn) if pos is None else pos
        return self.llm(inputs_embeds=x, attention_mask=attn, **kw)

    def _embed(self, ids: list[int]) -> torch.Tensor:
        if not ids:
            return torch.zeros(0, self.hidden, dtype=self.dtype, device=self.dev)
        with torch.no_grad():
            return self.emb(torch.tensor(ids, dtype=torch.long, device=self.dev))

    def context(self, soft: torch.Tensor | None, lefts: list[list[int]], rights: list[list[int]]):
        """-> (inputs_embeds (B, n, H), attention (B, n)), rows padded on the left.

        soft: None (no soft tokens), (B, H) or (B, k, H). Gradients flow through `soft` only."""
        B = len(rights)
        if soft is not None:
            soft = soft.to(self.dtype)
            soft = soft.unsqueeze(1) if soft.dim() == 2 else soft
            if soft.shape[0] != B:
                raise ValueError(f"{soft.shape[0]} soft prompts for {B} prompts")
        rows = []
        for i in range(B):
            pieces = [self._embed(lefts[i])]
            if soft is not None:
                pieces.append(soft[i])
            pieces.append(self._embed(rights[i]))
            rows.append(torch.cat(pieces, dim=0))
        n = max(r.shape[0] for r in rows)
        pad = self._embed([self.pad_id])
        attn = torch.zeros(B, n, dtype=torch.long, device=self.dev)
        out = []
        for i, r in enumerate(rows):
            gap = n - r.shape[0]
            attn[i, gap:] = 1
            out.append(torch.cat([pad.expand(gap, -1), r], dim=0) if gap else r)
        return torch.stack(out, dim=0), attn

    def prompt_targets(self, lefts: list[list[int]], rights: list[list[int]], n_soft: int) -> torch.Tensor:
        """(B, n) token ids of the prompt tokens AFTER the soft tokens (label, instruction, template), aligned
        with `context` (left padded); -100 everywhere else. Used only when the loss also covers the prompt, as
        in the Thought2Text code. Tokens before the soft tokens are left out: their loss cannot depend on the
        adapter, so they add nothing to its gradient."""
        rows = [[-100] * (len(le) + n_soft) + list(r) for le, r in zip(lefts, rights)]
        n = max(len(r) for r in rows)
        return torch.tensor([[-100] * (n - len(r)) + r for r in rows], dtype=torch.long, device=self.dev)

    def _teacher_forced(self, x_ctx, attn_ctx, cap_ids, cap_len):
        B, L = cap_ids.shape[0], int(cap_len.max())
        ids = cap_ids[:, :L]
        with torch.no_grad():
            cap_emb = self.emb(ids)
        x = torch.cat([x_ctx, cap_emb.to(x_ctx.dtype)], dim=1)
        n_ctx = x_ctx.shape[1]
        mask = torch.arange(L, device=ids.device)[None, :] < cap_len[:, None]
        attn = torch.cat([attn_ctx, mask.long()], dim=1)
        logits = self._forward(x, attn, use_cache=False).logits
        pred = logits[:, n_ctx - 1: n_ctx - 1 + L][mask].float()        # position t predicts token t + 1
        tgt = ids[mask]
        nll = F.cross_entropy(pred, tgt, reduction="none")
        rows = torch.arange(B, device=ids.device)[:, None].expand(B, L)[mask]
        return logits, n_ctx, nll, rows, pred.argmax(-1) == tgt

    def nll(self, x_ctx: torch.Tensor, attn_ctx: torch.Tensor, cap_ids: torch.Tensor, cap_len: torch.Tensor):
        """Teacher-forced pass over [context][reference caption]. Returns, for caption tokens only: per-token
        NLL, the batch row of every token, and whether the most likely token equals the reference token."""
        return self._teacher_forced(x_ctx, attn_ctx, cap_ids, cap_len)[2:]

    def nll_with_prompt(self, x_ctx, attn_ctx, cap_ids, cap_len, ctx_targets: torch.Tensor):
        """As `nll`, plus the per-token NLL of the prompt tokens marked in ctx_targets (see prompt_targets).
        -> (caption nll, rows, correct, prompt nll)."""
        logits, n_ctx, nll, rows, corr = self._teacher_forced(x_ctx, attn_ctx, cap_ids, cap_len)
        tgt = ctx_targets[:, 1:]                                         # token at position p is predicted at p - 1
        keep = tgt != -100
        p_nll = F.cross_entropy(logits[:, : n_ctx - 1][keep].float(), tgt[keep], reduction="none")
        return nll, rows, corr, p_nll

    @staticmethod
    def _pick(logits: torch.Tensor, seen: torch.Tensor | None, penalty: float):
        """Next token of every row. With penalty != 1 the choice is made on logits in which every token the row
        has already GENERATED is divided by the penalty (multiplied if negative) - the rule of the
        `repetition_penalty` option of transformers, which the Thought2Text scripts set to 1.1. As there, the
        prompt does not count (generation from embeddings has no prompt ids). The log-probability returned is
        the model's own, without the penalty."""
        logits = logits.float()
        logp = F.log_softmax(logits, dim=-1)
        if seen is not None and penalty != 1.0:
            logits = torch.where(seen, torch.where(logits < 0, logits * penalty, logits / penalty), logits)
        nxt = logits.argmax(-1)
        return nxt, logp.gather(1, nxt[:, None]).squeeze(1)

    @torch.no_grad()
    def greedy(self, x_ctx: torch.Tensor, attn_ctx: torch.Tensor, max_new_tokens: int, repetition_penalty: float = 1.0):
        """Explicit greedy loop (no cache): next token = argmax; stop at the end token or the length limit.
        Returns per row: token ids without the end token, the stop reason, log-probability of every
        generated token (including the end token when it was produced)."""
        B = x_ctx.shape[0]
        x, attn = x_ctx, attn_ctx
        pad_emb = self._embed([self.pad_id])
        done = torch.zeros(B, dtype=torch.bool, device=x.device)
        tokens: list[list[int]] = [[] for _ in range(B)]
        logps: list[list[float]] = [[] for _ in range(B)]
        reasons = ["length_limit"] * B
        seen = None
        for step in range(int(max_new_tokens)):
            logits = self._forward(x, attn, use_cache=False).logits
            if seen is None and repetition_penalty != 1.0:
                seen = torch.zeros(B, logits.shape[-1], dtype=torch.bool, device=x.device)
            nxt, lp = self._pick(logits[:, -1], seen, float(repetition_penalty))
            if seen is not None:
                seen.scatter_(1, nxt[:, None], True)
            for b in range(B):
                if done[b]:
                    continue
                logps[b].append(float(lp[b]))
                if int(nxt[b]) == self.end_id:
                    done[b], reasons[b] = True, "end_token"
                else:
                    tokens[b].append(int(nxt[b]))
            if bool(done.all()) or step == int(max_new_tokens) - 1:
                break
            nxt_emb = self.emb(nxt).to(x.dtype)
            nxt_emb[done] = pad_emb.to(x.dtype)
            x = torch.cat([x, nxt_emb[:, None]], dim=1)
            attn = torch.cat([attn, (~done).long()[:, None]], dim=1)
        return tokens, reasons, logps

    @torch.no_grad()
    def greedy_cached(self, x_ctx: torch.Tensor, attn_ctx: torch.Tensor, max_new_tokens: int, repetition_penalty: float = 1.0):
        """Greedy decoding with the LLM's key/value cache: the left-padded prompts are encoded once, afterwards
        only the new token of every row is fed, at its explicit position (number of real tokens before it).
        A row that has produced the end token is fed masked padding from then on while the other rows go on.
        Same decisions as `greedy` (which re-encodes everything at every step and is kept as the reference);
        returns the same three lists."""
        B = x_ctx.shape[0]
        attn = attn_ctx
        pad_emb = self._embed([self.pad_id])
        done = torch.zeros(B, dtype=torch.bool, device=x_ctx.device)
        tokens: list[list[int]] = [[] for _ in range(B)]
        logps: list[list[float]] = [[] for _ in range(B)]
        reasons = ["length_limit"] * B
        out = self._forward(x_ctx, attn, use_cache=True)
        seen = (torch.zeros(B, out.logits.shape[-1], dtype=torch.bool, device=x_ctx.device) if repetition_penalty != 1.0 else None)
        for step in range(int(max_new_tokens)):
            nxt, lp = self._pick(out.logits[:, -1], seen, float(repetition_penalty))
            if seen is not None:
                seen.scatter_(1, nxt[:, None], True)
            for b in range(B):
                if done[b]:
                    continue
                logps[b].append(float(lp[b]))
                if int(nxt[b]) == self.end_id:
                    done[b], reasons[b] = True, "end_token"
                else:
                    tokens[b].append(int(nxt[b]))
            if bool(done.all()) or step == int(max_new_tokens) - 1:
                break
            nxt_emb = self.emb(nxt).to(x_ctx.dtype)
            nxt_emb[done] = pad_emb.to(x_ctx.dtype)
            attn = torch.cat([attn, (~done).long()[:, None]], dim=1)     # finished rows: masked padding from now on
            out = self._forward(nxt_emb[:, None], attn, pos=self.positions(attn)[:, -1:], use_cache=True,
                                **{self._cache_arg(): self._cache_of(out)})
        return tokens, reasons, logps

    def _cache_arg(self) -> str:
        """Name of the forward argument that takes the key/value cache: `past_key_values` in transformers 4.x,
        `cache` in newer releases (which warn about the old name)."""
        if not hasattr(self, "_cache_kw"):
            import inspect
            try:
                params = inspect.signature(self.llm.forward).parameters
            except (TypeError, ValueError):
                params = {}
            self._cache_kw = "cache" if "cache" in params else "past_key_values"
        return self._cache_kw

    @staticmethod
    def _cache_of(out):
        c = getattr(out, "past_key_values", None)
        c = getattr(out, "cache", None) if c is None else c
        if c is None:
            raise RuntimeError("the LLM returned no key/value cache; set b2t.generate.use_cache=false")
        return c

    def decode(self, tokens: list[list[int]]) -> tuple[list[str], list[str]]:
        raw = [self.tok.decode(t, skip_special_tokens=True) for t in tokens]
        return raw, [postprocess_caption(t) for t in raw]


def tokenize_refs(tok, captions: list[str], end_id: int, max_tokens: int):
    """-> (ids (N, L) padded with end_id, lengths (N,), number truncated). Every row ends with end_id."""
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
# vector helpers
# ----------------------------------------------------------------------------------------------------------
def recenter(z: torch.Tensor, mu_src: torch.Tensor, mu_tgt: torch.Tensor) -> torch.Tensor:
    """Move the cloud of source vectors onto the mean of the target cloud and renormalise:
    z' = normalize(z - mu_src + mu_tgt). Both means must be computed on the TRAINING split."""
    return F.normalize(z - mu_src.reshape(1, -1) + mu_tgt.reshape(1, -1), dim=-1)


def add_input_noise(z: torch.Tensor, ncfg: dict | None, gen: torch.Generator) -> torch.Tensor:
    """CapDec-style input noise for adapter training on picture vectors: with probability `prob` add
    Gaussian noise of relative size sigma ~ U[sigma_min, sigma_max] (expected L2 length sigma for a unit
    vector) and renormalise. ncfg None or prob 0 returns z unchanged."""
    if not ncfg or float(ncfg.get("prob", 0.0)) <= 0:
        return z
    B, D = z.shape
    use = torch.rand(B, generator=gen) < float(ncfg["prob"])
    lo, hi = float(ncfg["sigma_min"]), float(ncfg["sigma_max"])
    sigma = lo + (hi - lo) * torch.rand(B, generator=gen)
    eps = torch.randn(B, D, generator=gen) / math.sqrt(D)
    noisy = F.normalize(z + (sigma * use.float())[:, None].to(z.device) * eps.to(z.device), dim=-1)
    return noisy


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    if not rows:
        return
    keys = list(columns) if columns else []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------------------------------------
# loss over a fixed set
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def reference_nll(lm: PromptLM, builder: PromptBuilder, adapter, z: torch.Tensor | None, labels: list[str | None],
                  cap_ids: torch.Tensor, cap_len: torch.Tensor, batch_size: int):
    """Token-averaged NLL of the reference captions. z None = prompt without soft tokens.
    Returns ({loss, tok_acc}, per-sample mean NLL (N,))."""
    N = cap_ids.shape[0]
    per = torch.zeros(N, dtype=torch.float32, device=cap_ids.device)
    n_correct = 0
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        soft = adapter(z[s:e]) if z is not None else None
        lefts, rights = builder.batch(labels[s:e], with_soft=z is not None)
        x, attn = lm.context(soft, lefts, rights)
        nll, rows, corr = lm.nll(x, attn, cap_ids[s:e], cap_len[s:e])
        per.index_add_(0, rows + s, nll)
        n_correct += int(corr.sum())
    n_tok = int(cap_len.sum())
    return ({"loss": float(per.sum()) / n_tok, "tok_acc": n_correct / n_tok},
            (per / cap_len.to(per.dtype)).cpu().numpy())


# ----------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------
def train_adapter(lm: PromptLM, builder: PromptBuilder, data: dict, spec: dict, out: Path, ck_dir: Path, log,
                  init_state: dict | None = None, embed_norm_median: float | None = None) -> dict:
    """Train one adapter (the only trainable module). Training and validation data only.

    data:  z_tr (N, D), z_va (M, D) unit vectors on lm.dev; cap_tr/len_tr, cap_va/len_va token tensors;
           concepts_va (list); labels_tr, labels_va_infer, labels_va_true: lists of label text or None
           (labels_va_infer is what inference would put in the prompt: predicted labels in the label variants).
    spec:  n_soft_tokens, seed, train{epochs, batch_size, lr, betas, weight_decay, lr_schedule, warmup_steps,
           min_lr_ratio, grad_clip, eval_every_steps, select_by, early_stop{patience, min_evals, min_delta},
           input_noise, resume}, eval{batch_size}
    Files: metrics.csv (one row per evaluation), summary.json; checkpoints adapter_best.pt / adapter_last.pt.
    A run that was interrupted continues from adapter_last.pt when train.resume is true.
    """
    T, E = spec["train"], spec.get("eval", {})
    dev, seed = lm.dev, int(spec.get("seed", 2023))
    out.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    z_tr, z_va = data["z_tr"], data["z_va"]
    cap_tr, len_tr, cap_va, len_va = data["cap_tr"], data["len_tr"], data["cap_va"], data["len_va"]
    n_tr, n_va = z_tr.shape[0], z_va.shape[0]
    use_label = data.get("labels_tr") is not None
    lab_tr = data["labels_tr"] if use_label else [None] * n_tr
    lab_va = data["labels_va_infer"] if use_label else [None] * n_va
    lab_va_true = data.get("labels_va_true") if use_label else None

    torch.manual_seed(seed)
    adapter = LinearAdapter(z_tr.shape[1], lm.hidden, n_tokens=int(spec.get("n_soft_tokens", 1))).to(dev)
    if init_state is not None:
        adapter.load_state_dict(init_state)
    elif embed_norm_median is not None and T.get("init_match_embed_norm", True):
        adapter.match_norm(z_tr[:2048], embed_norm_median)
    opt = torch.optim.AdamW(adapter.parameters(), lr=float(T["lr"]), betas=tuple(T.get("betas", (0.9, 0.999))),
                            weight_decay=float(T.get("weight_decay", 0.0)))
    bs, epochs = int(T["batch_size"]), int(T["epochs"])
    spe = n_tr // bs
    if spe < 1:
        raise ValueError(f"batch size {bs} is larger than the training set ({n_tr})")
    total = sched_total = epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(
        s, sched_total, int(T.get("warmup_steps", 0)), float(T.get("min_lr_ratio", 0.0)), T.get("lr_schedule", "cosine")))
    max_steps = int(T.get("max_steps") or 0)                        # > 0: stop early (timing / smoke runs only)
    if max_steps:
        total = min(total, max_steps)
    eval_every = int(T.get("eval_every_steps") or 0) or spe
    select_by = T.get("select_by", "val_loss")
    loss_scope = T.get("loss_scope", "caption")
    if loss_scope not in ("caption", "prompt_and_caption"):
        raise ValueError(f"train.loss_scope must be caption or prompt_and_caption, got {loss_scope!r}")
    es = T.get("early_stop", {}) or {}
    stopper = EarlyStopper("min", int(es.get("patience", 0)), int(es.get("min_evals", 0)), float(es.get("min_delta", 0.0)))
    clip = float(T.get("grad_clip") or 0.0)
    ebs = int(E.get("batch_size", 64))
    perm_va = torch.from_numpy(np.asarray(concept_derangement(data["concepts_va"], seed)[0])).to(dev)
    z_mean = F.normalize(z_tr.mean(0, keepdim=True), dim=-1)

    rows: list[dict] = []
    step, start_epoch, skip = 0, 1, 0
    last = ck_dir / "adapter_last.pt"
    if T.get("resume", True) and last.exists() and (out / "metrics.csv").exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        if ck.get("fingerprint") != _fingerprint(spec, data):
            raise ValueError(f"{last} belongs to a different configuration; remove it or use another tag")
        adapter.load_state_dict(ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        step = int(ck["step"])
        rows = [{k: (int(float(v)) if k in ("eval", "step", "is_best") else float(v)) for k, v in r.items()}
                for r in read_csv_rows(out / "metrics.csv") if int(float(r["step"])) <= step]
        for r in rows:
            stopper.update(int(r["eval"]), float(r[select_by]))
        start_epoch, skip = step // spe + 1, step % spe
        log.info(f"resuming from {last} at step {step} (epoch {start_epoch}, {len(rows)} evaluations so far)")

    def do_eval(step_now: int) -> bool:
        adapter.eval()
        t_ev = time.time()
        m = {"eval": len(rows), "step": step_now, "epoch": round(step_now / spe, 4), "lr": opt.param_groups[0]["lr"]}
        r, _ = reference_nll(lm, builder, adapter, z_va, lab_va, cap_va, len_va, ebs)
        rs, _ = reference_nll(lm, builder, adapter, z_va[perm_va], lab_va, cap_va, len_va, ebs)   # vector shuffled, label kept
        rm, _ = reference_nll(lm, builder, adapter, z_mean.expand(n_va, -1), lab_va, cap_va, len_va, ebs)
        m.update({"val_loss": r["loss"], "val_tok_acc": r["tok_acc"], "val_loss_shuffled_vec": rs["loss"],
                  "val_loss_meanvec": rm["loss"], "val_gap_shuffled_vec": rs["loss"] - r["loss"],
                  "val_gap_meanvec": rm["loss"] - r["loss"]})
        if lab_va_true is not None:
            rt, _ = reference_nll(lm, builder, adapter, z_va, lab_va_true, cap_va, len_va, ebs)
            m["val_loss_true_label"] = rt["loss"]
        if select_by not in m:
            raise KeyError(f"train.select_by={select_by!r} is not computed; choose from {sorted(m)}")
        improved, stop = stopper.update(m["eval"], m[select_by])
        m["is_best"] = int(improved)
        m["eval_seconds"] = round(time.time() - t_ev, 2)
        rows.append(m)
        ck = {"adapter": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}, "in_dim": adapter.in_dim,
              "out_dim": adapter.out_dim, "n_tokens": adapter.n_tokens, "step": step_now, "metrics": m,
              "use_label": use_label, "select_by": select_by, "fingerprint": _fingerprint(spec, data),
              "git": git_info(), "created": now_str()}
        if improved:
            _atomic_save(ck, ck_dir / "adapter_best.pt")
        _atomic_save({**ck, "optimizer": opt.state_dict(), "scheduler": sched.state_dict()}, last)
        write_csv(out / "metrics.csv", rows)
        log.info(f"eval {m['eval']:2d} step {step_now:5d} | val {m['val_loss']:.4f} | vector shuffled "
                 f"{m['val_loss_shuffled_vec']:.4f} | mean vector {m['val_loss_meanvec']:.4f}"
                 + (f" | true label {m['val_loss_true_label']:.4f}" if "val_loss_true_label" in m else "")
                 + (" | BEST" if improved else f" | no gain x{stopper.bad_epochs}"))
        return stop

    t0 = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if not rows:
        do_eval(0)
    gen = torch.Generator().manual_seed(seed)                      # batch order
    noise_gen = torch.Generator().manual_seed(seed + 1)
    stop, stop_reason, n_steps_now = False, "max_epochs", 0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_tr, generator=gen)                 # drawn for every epoch so a resumed run sees the same order
        for b in range(spe):
            idx = perm[b * bs: (b + 1) * bs]
            if epoch < start_epoch or (epoch == start_epoch and b < skip):
                add_input_noise(z_tr[idx.to(dev)], T.get("input_noise"), noise_gen)   # keep the noise stream in step
                continue
            adapter.train()
            z_in = add_input_noise(z_tr[idx.to(dev)], T.get("input_noise"), noise_gen)
            lefts, rights = builder.batch([lab_tr[int(i)] for i in idx], with_soft=True)
            x, attn = lm.context(adapter(z_in), lefts, rights)
            if loss_scope == "prompt_and_caption":                       # Thought2Text code: every text token after the embedding
                nll, _, _, p_nll = lm.nll_with_prompt(x, attn, cap_tr[idx.to(dev)], len_tr[idx.to(dev)],
                                                      lm.prompt_targets(lefts, rights, adapter.n_tokens))
                loss = torch.cat([nll, p_nll]).mean()
            else:
                nll, _, _ = lm.nll(x, attn, cap_tr[idx.to(dev)], len_tr[idx.to(dev)])
                loss = nll.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), clip if clip > 0 else float("inf"))
            opt.step()
            sched.step()
            step += 1
            n_steps_now += 1
            if step % eval_every == 0 or step == total:
                stop = do_eval(step)
                if stop:
                    stop_reason = "early_stop"
                    break
                if step == total:
                    stop, stop_reason = True, "max_steps" if max_steps and total == max_steps else "max_epochs"
                    break
        if stop:
            break
    seconds = time.time() - t0
    best = torch.load(ck_dir / "adapter_best.pt", map_location=dev, weights_only=False)
    summary = {
        "n_train": n_tr, "n_val": n_va, "use_label": use_label, "n_soft_tokens": adapter.n_tokens,
        "adapter_params": sum(p.numel() for p in adapter.parameters()), "in_dim": adapter.in_dim,
        "select_by": select_by, "best_eval": int(best["metrics"]["eval"]), "best_step": int(best["step"]),
        "best_metrics": best["metrics"], "steps_run": step, "total_steps": total, "stop_reason": stop_reason,
        "train_seconds_this_run": round(seconds, 1),
        "seconds_per_step_incl_evals": round(seconds / n_steps_now, 3) if n_steps_now else None,
        "eval_seconds_mean": round(float(np.mean([r["eval_seconds"] for r in rows if "eval_seconds" in r])), 2) if rows else None,
        "seconds_per_step_train_only": round(max(seconds - sum(r.get("eval_seconds", 0.0) for r in rows[-(n_steps_now // eval_every + 1):]), 0.0)
                                             / n_steps_now, 3) if n_steps_now else None,
        "n_evals": len(rows), "batch_size": bs, "steps_per_epoch": spe, "max_epochs": epochs,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None,
        "init_from_checkpoint": init_state is not None, "input_noise": T.get("input_noise"), "loss_scope": loss_scope,
        "selection_note": "val_loss is always the NLL of the reference caption only, whatever the training loss covers",
        "prompt_example": builder.describe(lab_tr[0], True),
        "data_scope": "training and validation splits only",
        "checkpoint_best": str(ck_dir / "adapter_best.pt"), "git": git_info(), "created": now_str(),
    }
    save_json(summary, out / "summary.json")
    return summary


def _fingerprint(spec: dict, data: dict) -> str:
    """What must be equal for a resumed run: recipe, data sizes and whether labels are in the prompt."""
    T = {k: v for k, v in spec["train"].items() if k != "resume"}
    return json.dumps({"train": T, "k": int(spec.get("n_soft_tokens", 1)), "seed": int(spec.get("seed", 2023)),
                       "n_tr": int(data["z_tr"].shape[0]), "n_va": int(data["z_va"].shape[0]),
                       "dim": int(data["z_tr"].shape[1]), "label": data.get("labels_tr") is not None,
                       "id": data.get("data_id")}, sort_keys=True, default=str)


# ----------------------------------------------------------------------------------------------------------
# generation
# ----------------------------------------------------------------------------------------------------------
def system_plan(label_trained: bool, has_image_reference: bool, extra_reference_label: bool = True) -> list[dict]:
    """Which caption sets one trained adapter produces.

    soft:   real | shuffled | mean | random | image | none
    label:  none | pred | pred_donor (label of the sample whose vector is used) | true
    Systems whose name starts with "ref:" use something an EEG-only system could not have (the true label or
    the feature of the picture itself). They are reported in their own block.

    A label-trained adapter yields ALL / ONLY_OBJ / ONLY_EEG / OBJ+RAND_EMB as INFERENCE ablations of one and
    the same model, as in the Thought2Text scripts (inference.py, inference_chance.py, inference_only_eeg.py,
    inference_chance2.py). An adapter trained without a label ("eeg:*") is a different system and is never
    called ONLY_EEG.
    """
    if not label_trained:
        plan = [
            {"system": "eeg:real", "soft": "real", "label": "none"},
            {"system": "eeg:shuffled_vec", "soft": "shuffled", "label": "none"},
            {"system": "eeg:constant_mean", "soft": "mean", "label": "none"},
        ]
    else:
        plan = [
            # the four settings of the Thought2Text paper, all run on the same trained adapter (inference ablations)
            {"system": "ALL", "soft": "real", "label": "pred", "paper_ablation": True},
            {"system": "ONLY_OBJ", "soft": "none", "label": "pred", "paper_ablation": True},
            {"system": "ONLY_EEG", "soft": "real", "label": "none", "paper_ablation": True},
            {"system": "OBJ+RAND_EMB", "soft": "random", "label": "pred", "paper_ablation": True},
            # controls that are not in the paper
            {"system": "ALL:shuffled_vec_fixed_label", "soft": "shuffled", "label": "pred"},
            {"system": "ALL:shuffled_joint", "soft": "shuffled", "label": "pred_donor"},
            {"system": "ALL:constant_mean_fixed_label", "soft": "mean", "label": "pred"},
        ]
        if extra_reference_label:
            plan.append({"system": "ref:oracle_label", "soft": "real", "label": "true"})
    if has_image_reference:
        plan.append({"system": "ref:image_feature", "soft": "image", "label": "pred" if label_trained else "none"})
    for p in plan:
        p.setdefault("paper_ablation", False)
        p["uses_ground_truth"] = p["label"] == "true"
        p["uses_test_image"] = p["soft"] == "image"
        if (p["uses_ground_truth"] or p["uses_test_image"]) != p["system"].startswith("ref:"):
            raise AssertionError(f"reference systems must carry the ref: prefix: {p}")
    return plan


def image_plan(label_trained: bool, label: str = "pred") -> list[dict]:
    """Caption sets of an adapter that is fed PICTURE vectors (image pre-training stage). All of them are
    references: they show what the adapter and the LLM do when the input is the picture feature itself.
    label: "pred" (labels from EEG retrieval, so only the vector differs from the EEG system) or "true"."""
    lab = label if label_trained else "none"
    plan = [{"system": "ref:image_feature", "soft": "real", "label": lab},
            {"system": "ref:image_shuffled", "soft": "shuffled", "label": lab},
            {"system": "ref:image_constant", "soft": "mean", "label": lab}]
    for p in plan:
        p["uses_ground_truth"], p["uses_test_image"], p["paper_ablation"] = lab == "true", True, False
    return plan


def random_embedding(n: int, dim: int, seed: int) -> torch.Tensor:
    """Input of the OBJ+RAND_EMB setting. The Thought2Text script (inference_chance2.py) replaces the EEG
    embedding by `torch.rand` of the same shape (uniform on [0, 1)) and sends it through the trained projector.
    Same here; the only change is the rescaling to unit norm, because this adapter has only ever seen
    unit-norm vectors (the paper's projector sees unnormalised 512-d embeddings)."""
    return F.normalize(torch.rand(n, dim, generator=torch.Generator().manual_seed(int(seed))), dim=-1)


@torch.no_grad()
def generate_systems(lm: PromptLM, builder: PromptBuilder, adapter, z: torch.Tensor, z_mean: torch.Tensor,
                     concepts: list[str], sample_ids: list[int], plan: list[dict], gcfg: dict, ident: dict,
                     labels_pred: LabelSet | None = None, labels_true: LabelSet | None = None,
                     z_image: torch.Tensor | None = None, log=None) -> list[dict]:
    """Greedy captions for every system of `plan`. No reference caption is read here.

    z:           (N, D) vectors of the evaluated split, in the adapter's input space
    z_mean:      (1, D) mean direction of the TRAINING vectors (constant control)
    concepts:    true concept per sample. Used only to build the shuffle pairing (a different object for
                 every sample) and to record whether a predicted label was right; never put in a prompt
                 except by the declared reference system.
    labels_pred: labels from EEG retrieval; labels_true: ground truth, accepted only for "ref:" systems.
    """
    N = z.shape[0]
    bs, max_new = int(gcfg.get("batch_size", 50)), int(gcfg["max_new_tokens"])
    rep = float(gcfg.get("repetition_penalty", 1.0))
    seed = int(gcfg.get("control_seed", 2023))
    perm = np.asarray(concept_derangement(concepts, seed)[0])
    rand = random_embedding(N, z.shape[1], seed).to(z.device)
    correct = label_correct(labels_pred, concepts) if labels_pred is not None else [None] * N
    adapter.eval()
    rows: list[dict] = []
    for p in plan:
        name, is_ref = p["system"], p["system"].startswith("ref:")
        soft_src = {"real": z, "shuffled": z[torch.from_numpy(perm).to(z.device)], "mean": z_mean.expand(N, -1),
                    "random": rand, "image": z_image, "none": None}[p["soft"]]
        if p["soft"] == "image" and z_image is None:
            raise ValueError(f"{name}: picture vectors were not provided")
        if p["label"] == "none":
            lab_set, lab = None, [None] * N
        else:
            lab_set = {"pred": labels_pred, "pred_donor": labels_pred.take(perm) if labels_pred is not None else None,
                       "true": labels_true}[p["label"]]
            if lab_set is None:
                raise ValueError(f"{name}: needs {p['label']} labels, none were provided")
            lab = lab_set.labels
        assert_no_ground_truth(lab_set, name, is_ref and bool(p["uses_ground_truth"]))
        t0 = time.time()
        for s in range(0, N, bs):
            e = min(N, s + bs)
            soft = adapter(soft_src[s:e]) if soft_src is not None else None
            lefts, rights = builder.batch(lab[s:e], with_soft=soft is not None)
            x, attn = lm.context(soft, lefts, rights)
            toks, reasons, logps = (lm.greedy_cached if gcfg.get("use_cache", True) else lm.greedy)(x, attn, max_new, rep)
            raw, clean = lm.decode(toks)
            for j in range(e - s):
                i = s + j
                rows.append({**ident, "system": name, "sample_id": int(sample_ids[i]), "concept": concepts[i],
                             "candidate_raw": raw[j], "candidate": clean[j], "n_tokens": len(toks[j]),
                             "stop_reason": reasons[j],
                             "gen_nll": -float(np.mean(logps[j])) if logps[j] else float("nan"),
                             "label_pred": "" if labels_pred is None else labels_pred.labels[i],
                             "label_correct": "" if correct[i] is None else int(correct[i]),
                             "label_source": "none" if lab_set is None else lab_set.source,
                             "soft_input": p["soft"], "paper_ablation": int(p.get("paper_ablation", False)),
                             "uses_ground_truth": int(p["uses_ground_truth"]),
                             "uses_test_image": int(p["uses_test_image"])})
        if log is not None:
            log.info(f"{name}: {N} captions in {time.time() - t0:.0f}s | e.g. {rows[-N]['candidate']!r}")
    return rows


@torch.no_grad()
def reference_nll_for_systems(lm: PromptLM, builder: PromptBuilder, adapter, z: torch.Tensor, z_mean: torch.Tensor,
                              concepts: list[str], plan: list[dict], cap_ids: torch.Tensor, cap_len: torch.Tensor,
                              gcfg: dict, labels_pred: LabelSet | None = None, labels_true: LabelSet | None = None,
                              z_image: torch.Tensor | None = None) -> dict[str, np.ndarray]:
    """Evaluation-side diagnostic, run AFTER generation: per-sample NLL of the reference caption for every
    system (same inputs as generate_systems). This is the only place where test references meet the LLM."""
    N, seed = z.shape[0], int(gcfg.get("control_seed", 2023))
    perm = np.asarray(concept_derangement(concepts, seed)[0])
    rand = random_embedding(N, z.shape[1], seed).to(z.device)
    out = {}
    for p in plan:
        soft_src = {"real": z, "shuffled": z[torch.from_numpy(perm).to(z.device)], "mean": z_mean.expand(N, -1),
                    "random": rand, "image": z_image, "none": None}[p["soft"]]
        if p["label"] == "none":
            lab_set, lab = None, [None] * N
        else:
            lab_set = {"pred": labels_pred, "pred_donor": labels_pred.take(perm) if labels_pred is not None else None,
                       "true": labels_true}[p["label"]]
            lab = lab_set.labels
        assert_no_ground_truth(lab_set, p["system"], p["system"].startswith("ref:") and bool(p["uses_ground_truth"]))
        _, per = reference_nll(lm, builder, adapter, soft_src, lab, cap_ids, cap_len, int(gcfg.get("batch_size", 50)))
        out[p["system"]] = per
    return out


@torch.no_grad()
def cache_check(lm: PromptLM, builder: PromptBuilder, adapter, z: torch.Tensor, labels: list[str | None], max_new_tokens: int,
                repetition_penalty: float = 1.0, single_rows: bool = False) -> dict:
    """Decode the same rows with and without the key/value cache and compare, row by row.

    Exact arithmetic gives identical captions. In bfloat16 the two code paths round differently (the logits of
    a 7B model move by a few tenths), so a step where the two best tokens are almost tied can flip and the rest
    of that caption then differs. This is therefore recorded, not asserted: for every row that differs, the
    first step at which the tokens differ and the model log-probability each path gave to its own choice there
    (a near tie shows as two nearly equal values). single_rows adds the comparison with every row decoded alone,
    without padding and without cache."""
    lefts, rights = builder.batch(labels, with_soft=True)
    soft = adapter(z)
    x, attn = lm.context(soft, lefts, rights)
    a, _, la = lm.greedy_cached(x, attn, max_new_tokens, repetition_penalty)
    b, _, lb = lm.greedy(x, attn, max_new_tokens, repetition_penalty)

    def compare(t1, l1, t2, l2):
        same = [u == v for u, v in zip(t1, t2)]
        dlp = [abs(p - q) for pa, pb, ok in zip(l1, l2, same) if ok for p, q in zip(pa, pb)]
        diffs = []
        for i, ok in enumerate(same):
            if ok:
                continue
            t = next((n for n, (u, v) in enumerate(zip(t1[i], t2[i])) if u != v), min(len(t1[i]), len(t2[i])))
            before = [abs(p - q) for p, q in zip(l1[i][:t], l2[i][:t])]
            diffs.append({"row": i, "first_different_step": int(t),
                          "logprob_of_own_choice": [round(float(l1[i][t]), 4) if t < len(l1[i]) else None,
                                                    round(float(l2[i][t]), 4) if t < len(l2[i]) else None],
                          "max_abs_logprob_diff_before": round(float(max(before)), 4) if before else 0.0})
        return {"identical_captions": int(sum(same)), "max_abs_logprob_diff_on_identical": float(max(dlp)) if dlp else None,
                "different": diffs}

    out = {"n": len(a), "dtype": str(lm.dtype).replace("torch.", ""), "explicit_positions": bool(lm.explicit_positions),
           "prompt_tokens_min_max": [int(min(len(u) + len(v) for u, v in zip(lefts, rights))), int(max(len(u) + len(v) for u, v in zip(lefts, rights)))],
           **compare(a, la, b, lb)}
    if single_rows:
        t1, l1 = [], []
        for i in range(len(a)):
            xi, ai = lm.context(soft[i:i + 1], lefts[i:i + 1], rights[i:i + 1])
            ti, _, li = lm.greedy(xi, ai, max_new_tokens, repetition_penalty)
            t1.append(ti[0]); l1.append(li[0])
        out["cached_batch_vs_single_rows"] = compare(a, la, t1, l1)
        out["uncached_batch_vs_single_rows"] = compare(b, lb, t1, l1)
    return out


def quick_text_stats(rows: list[dict], references: list[str] | None = None) -> dict:
    """Cheap per-system summary written next to the captions (object named, distinct captions)."""
    out = {}
    for name in dict.fromkeys(r["system"] for r in rows):
        rs = [r for r in rows if r["system"] == name]
        caps = [r["candidate"] for r in rs]
        d = {"n": len(rs), "n_distinct": len(set(caps)), "object_named": int(sum(mentions_concept(r["candidate"], r["concept"]) for r in rs)),
             "ended_by_end_token": int(sum(r["stop_reason"] == "end_token" for r in rs)),
             "most_common": max(set(caps), key=caps.count), "most_common_count": max(caps.count(c) for c in set(caps))}
        if references is not None:
            d["unigram_f1"] = float(np.mean([unigram_f1(c, ref) for c, ref in zip(caps, references)]))
        out[name] = d
    return out


__all__ = ["SOFT", "GEN_COLUMNS", "PromptBuilder", "PromptLM", "tokenize_refs", "recenter", "add_input_noise",
           "reference_nll", "train_adapter", "system_plan", "random_embedding", "image_plan", "generate_systems", "cache_check", "reference_nll_for_systems",
           "quick_text_stats", "write_csv", "read_csv_rows", "GROUND_TRUTH"]
