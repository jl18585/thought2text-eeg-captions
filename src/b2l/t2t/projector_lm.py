"""Frozen LLM + linear multimodal projector for Thought2Text (dual-track `author` vs `clean`).

Implements the exact projector (`nn.Linear(embed_dim, hidden_size)`) and both:
- `author` protocol: reproduces `abhijitmishra/Thought2Text/model.py`, `datautils.py`, and
  `inference*.py` including full-sequence CE loss, `pad_token_id = eos_token_id` length
  slicing, `suffix.strip()` at inference, `ONLY_OBJ` prompt leak, and `torch.rand()` noise.
- `clean` protocol: fixes EOS/PAD truncation, masks prompt tokens in CE loss (caption +
  end-of-turn token only), uses exact training/inference prompt consistency, slices prompt
  tokens cleanly for `ONLY_OBJ`, and supports matched-norm Gaussian noise for `OBJ+RAND_EMB`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..hf_utils import from_pretrained_dtype, torch_dtype

IGNORE_INDEX = -100
IMAGE_PLACEHOLDER = "<image>"
LABEL_PLACEHOLDER = "<label_string>"


def load_frozen_llm(
    model_name: str,
    dtype_name: str = "bfloat16",
    device: torch.device | str = "auto",
    load_in_8bit: bool = False,
    gradient_checkpointing: bool = False,
):
    """Load a frozen causal LLM and tokenizer cleanly (bfloat16 or optional 8-bit)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if load_in_8bit:
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(load_in_8bit=True, load_in_4bit=False)
        llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=qcfg,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
    else:
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        dt = torch_dtype(dtype_name) if dev.type == "cuda" else torch.float32
        llm = from_pretrained_dtype(AutoModelForCausalLM, model_name, dt, low_cpu_mem_usage=True).to(dev)

    llm.requires_grad_(False)
    if gradient_checkpointing and hasattr(llm, "gradient_checkpointing_enable"):
        llm.gradient_checkpointing_enable()
        if hasattr(llm, "enable_input_require_grads"):
            llm.enable_input_require_grads()
    llm.eval()
    return llm, tok


def _render_chat_or_plain(
    tok,
    system_prompt: str | None,
    user_content: str,
    assistant_content: str | None = None,
    add_generation_prompt: bool = False,
    model_name: str = "",
) -> str:
    """Render prompt with tokenizer chat template if available, else plain fallback (for tiny tests)."""
    if getattr(tok, "chat_template", None):
        msgs = []
        if system_prompt and "gemma" not in model_name.lower():
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_content})
        if assistant_content is not None:
            msgs.append({"role": "assistant", "content": assistant_content})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)

    # Plain fallback (used when testing with minimal synthetic tokenizers without a chat_template).
    parts = []
    if system_prompt:
        parts.append(f"System: {system_prompt}\n")
    parts.append(f"User: {user_content}\nAssistant:")
    if assistant_content is not None:
        eos = tok.eos_token or ""
        parts.append(f" {assistant_content}{eos}")
    return "".join(parts)


def _tok_ids(tok, text: str, max_len: int | None = None) -> list[int]:
    if not text:
        return []
    kw: dict[str, Any] = {"add_special_tokens": False}
    if max_len is not None:
        kw["truncation"] = True
        kw["max_length"] = int(max_len)
    return [int(i) for i in tok(text, **kw)["input_ids"]]


@dataclass
class TokenizationAudit:
    author_truncated_prefix_tokens: int = 0
    author_truncated_suffix_tokens: int = 0


def build_training_example(
    tok,
    label_string: str,
    caption: str,
    proto: dict[str, Any],
    model_name: str = "",
) -> dict[str, Any]:
    """Tokenize one `(label_string, caption)` pair under `author` or `clean` protocol."""
    pcfg = proto["prompt"]
    tcfg = proto["tokenization"]
    lcfg = proto["loss"]
    max_len = int(tcfg.get("max_len", 512))
    user_tmpl = str(pcfg["user_with_label"])
    user_text = user_tmpl.replace(LABEL_PLACEHOLDER, label_string)
    system = pcfg.get("system")

    eos_id = tok.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id")

    if tcfg.get("author_eos_pad_slice", False):
        # Exact reproduction of `datautils.py:183-209` + `model.py:241-298`.
        rendered = _render_chat_or_plain(
            tok, system, user_text, assistant_content=caption, add_generation_prompt=False, model_name=model_name
        )
        prefix, suffix = rendered.split(IMAGE_PLACEHOLDER, 1)
        raw_pre = _tok_ids(tok, prefix, max_len=max_len)
        raw_suf = _tok_ids(tok, suffix, max_len=max_len)

        # In author's code: left-pad with eos_token_id, then count (ids != eos_token_id) and slice [-eff:].
        eff1 = sum(1 for x in raw_pre if x != eos_id)
        eff2 = sum(1 for x in raw_suf if x != eos_id)
        pre_ids = raw_pre[-eff1:] if eff1 > 0 else []
        suf_ids = raw_suf[-eff2:] if eff2 > 0 else []
        trunc_pre = len(raw_pre) - len(pre_ids)
        trunc_suf = len(raw_suf) - len(suf_ids)

        if lcfg.get("mask_prompt", False):
            # If someone explicitly pairs author slicing with prompt masking, mask up to assistant prompt.
            prompt_only = _render_chat_or_plain(
                tok, system, user_text, assistant_content=None, add_generation_prompt=True, model_name=model_name
            )
            _, suf_prompt = prompt_only.split(IMAGE_PLACEHOLDER, 1)
            n_suf_prompt = max(0, len(_tok_ids(tok, suf_prompt, max_len=max_len)) - trunc_suf)
            pre_labels = [IGNORE_INDEX] * len(pre_ids)
            suf_labels = [IGNORE_INDEX] * min(n_suf_prompt, len(suf_ids)) + suf_ids[min(n_suf_prompt, len(suf_ids)) :]
        else:
            pre_labels = list(pre_ids)
            suf_labels = list(suf_ids)

        return {
            "pre_ids": pre_ids,
            "suf_ids": suf_ids,
            "pre_labels": pre_labels,
            "suf_labels": suf_labels,
            "audit": TokenizationAudit(trunc_pre, trunc_suf),
        }

    # Clean protocol: render prompt with add_generation_prompt=True and full conversation separately.
    prompt_rendered = _render_chat_or_plain(
        tok, system, user_text, assistant_content=None, add_generation_prompt=True, model_name=model_name
    )
    prefix_text, post_prompt_text = prompt_rendered.split(IMAGE_PLACEHOLDER, 1)
    pre_ids = _tok_ids(tok, prefix_text, max_len=max_len)
    post_prompt_ids = _tok_ids(tok, post_prompt_text, max_len=max_len)

    # Encode caption + turn-end token (using chat template's suffix if available, else eos_id).
    cap_ids = _tok_ids(tok, caption, max_len=max_len)
    if not cap_ids or cap_ids[-1] != eos_id:
        cap_ids = cap_ids + [int(eos_id)]

    suf_ids = post_prompt_ids + cap_ids
    if lcfg.get("mask_prompt", True):
        pre_labels = [IGNORE_INDEX] * len(pre_ids)
        suf_labels = [IGNORE_INDEX] * len(post_prompt_ids) + list(cap_ids)
    else:
        pre_labels = list(pre_ids)
        suf_labels = list(suf_ids)

    return {
        "pre_ids": pre_ids,
        "suf_ids": suf_ids,
        "pre_labels": pre_labels,
        "suf_labels": suf_labels,
        "audit": TokenizationAudit(0, 0),
    }


def build_inference_prompt(
    tok,
    variant: str,
    pred_label_string: str,
    proto: dict[str, Any],
    model_name: str = "",
) -> dict[str, Any]:
    """Build tokenized prompt for one of the 5 Thought2Text variants."""
    pcfg = proto["prompt"]
    dcfg = proto["decoding"]
    system = pcfg.get("system")
    strip_suf = bool(pcfg.get("strip_suffix_on_infer", False))

    if variant == "ONLY_OBJ":
        mode = str(dcfg.get("only_obj_mode", "clean"))
        if mode == "author_buggy":
            user_text = str(pcfg["user_with_label"]).replace(LABEL_PLACEHOLDER, pred_label_string)
        else:
            user_text = str(pcfg["user_only_obj_clean"]).replace(LABEL_PLACEHOLDER, pred_label_string)
        rendered = _render_chat_or_plain(
            tok, system, user_text, assistant_content=None, add_generation_prompt=True, model_name=model_name
        )
        return {
            "rendered": rendered,
            "input_ids": _tok_ids(tok, rendered),
            "only_obj_mode": mode,
        }

    if variant == "ONLY_EEG":
        user_text = str(pcfg["user_only_eeg"])
    else:
        user_text = str(pcfg["user_with_label"]).replace(LABEL_PLACEHOLDER, pred_label_string)

    rendered = _render_chat_or_plain(
        tok, system, user_text, assistant_content=None, add_generation_prompt=True, model_name=model_name
    )
    prefix, suffix = rendered.split(IMAGE_PLACEHOLDER, 1)
    if strip_suf:
        suffix = suffix.strip()
    return {
        "rendered": rendered,
        "pre_ids": _tok_ids(tok, prefix),
        "suf_ids": _tok_ids(tok, suffix),
    }


class Thought2TextProjectorLM(nn.Module):
    """Frozen LLM + trainable linear multimodal projector (`embed_dim -> llm_hidden_size`)."""

    def __init__(self, llm: nn.Module, tok, embed_dim: int = 512, n_soft_tokens: int = 1):
        super().__init__()
        self.llm = llm
        self.tok = tok
        self.embed_dim = int(embed_dim)
        self.n_soft_tokens = int(n_soft_tokens)
        emb_layer = self.llm.get_input_embeddings()
        self.hidden_size = int(emb_layer.weight.shape[1])
        self.mm_proj = nn.Linear(self.embed_dim, self.hidden_size * self.n_soft_tokens)
        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        # Set only for an 8-bit LLM: the authors train with `--load_in_8bit --bf16`, i.e. the loss is computed
        # under bf16 autocast. None (default) leaves the forward pass exactly as it was.
        self.loss_autocast_dtype: torch.dtype | None = None

    @property
    def llm_device(self) -> torch.device:
        return self.llm.get_input_embeddings().weight.device

    @property
    def llm_dtype(self) -> torch.dtype:
        return self.llm.get_input_embeddings().weight.dtype

    def project(self, mm_embeds: torch.Tensor) -> torch.Tensor:
        proj_dev = self.mm_proj.weight.device
        proj_dtype = self.mm_proj.weight.dtype
        h = self.mm_proj(mm_embeds.to(device=proj_dev, dtype=proj_dtype))
        h = h.view(mm_embeds.shape[0], self.n_soft_tokens, self.hidden_size)
        return h.to(device=self.llm_device, dtype=self.llm_dtype)

    def _assemble_batch(
        self,
        pre_ids_list: list[list[int]],
        suf_ids_list: list[list[int]],
        mm_proj_embeds: torch.Tensor,
        pre_labels_list: list[list[int]] | None = None,
        suf_labels_list: list[list[int]] | None = None,
        left_pad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz = len(pre_ids_list)
        mm_len = int(mm_proj_embeds.shape[1])
        dev = self.llm_device
        dtype = self.llm_dtype
        emb_layer = self.llm.get_input_embeddings()

        lengths = [len(pre_ids_list[i]) + mm_len + len(suf_ids_list[i]) for i in range(bsz)]
        max_len = max(lengths)

        inputs_embeds = torch.zeros(bsz, max_len, self.hidden_size, device=dev, dtype=dtype)
        attention_mask = torch.zeros(bsz, max_len, device=dev, dtype=torch.long)
        labels = (
            torch.full((bsz, max_len), IGNORE_INDEX, device=dev, dtype=torch.long)
            if (pre_labels_list is not None and suf_labels_list is not None)
            else None
        )

        for i in range(bsz):
            p_ids = pre_ids_list[i]
            s_ids = suf_ids_list[i]
            total = len(p_ids) + mm_len + len(s_ids)
            start = (max_len - total) if left_pad else 0

            pos = start
            if p_ids:
                with torch.no_grad():
                    p_emb = emb_layer(torch.tensor(p_ids, device=dev, dtype=torch.long)).to(dtype)
                inputs_embeds[i, pos : pos + len(p_ids)] = p_emb
                if labels is not None:
                    labels[i, pos : pos + len(p_ids)] = torch.tensor(pre_labels_list[i], device=dev, dtype=torch.long)
                pos += len(p_ids)

            inputs_embeds[i, pos : pos + mm_len] = mm_proj_embeds[i]
            pos += mm_len

            if s_ids:
                with torch.no_grad():
                    s_emb = emb_layer(torch.tensor(s_ids, device=dev, dtype=torch.long)).to(dtype)
                inputs_embeds[i, pos : pos + len(s_ids)] = s_emb
                if labels is not None:
                    labels[i, pos : pos + len(s_ids)] = torch.tensor(suf_labels_list[i], device=dev, dtype=torch.long)
                pos += len(s_ids)

            attention_mask[i, start : start + total] = 1

        return inputs_embeds, attention_mask, labels

    def answer_logits(self, embeds, examples):
        """FP32 next-token logits only at supervised caption/EOS positions."""
        from .token_kd import shifted_answers

        inputs, mask, labels = self._assemble_batch(
            [r["pre_ids"] for r in examples], [r["suf_ids"] for r in examples],
            self.project(embeds), [r["pre_labels"] for r in examples],
            [r["suf_labels"] for r in examples], left_pad=False,
        )
        out = self.llm(inputs_embeds=inputs, attention_mask=mask, use_cache=False)
        return shifted_answers(out.logits, labels)

    def compute_loss(
        self,
        mm_embeds: torch.Tensor,
        pre_ids_list: list[list[int]],
        suf_ids_list: list[list[int]],
        pre_labels_list: list[list[int]],
        suf_labels_list: list[list[int]],
        left_pad: bool = True,
    ) -> torch.Tensor:
        use_ac = self.loss_autocast_dtype is not None and self.llm_device.type == "cuda"
        with torch.autocast("cuda", dtype=self.loss_autocast_dtype or torch.bfloat16, enabled=use_ac):
            proj = self.project(mm_embeds)
            inputs_embeds, attention_mask, labels = self._assemble_batch(
                pre_ids_list,
                suf_ids_list,
                proj,
                pre_labels_list=pre_labels_list,
                suf_labels_list=suf_labels_list,
                left_pad=left_pad,
            )
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
        return out.loss.float() if use_ac else out.loss

    @torch.no_grad()
    def generate_from_embed(
        self,
        mm_embed: torch.Tensor,
        pre_ids: list[int],
        suf_ids: list[int],
        max_new_tokens: int = 100,
        repetition_penalty: float = 1.1,
        do_sample: bool | None = False,
    ) -> tuple[str, int]:
        """Generate a caption for a single example given its multimodal embedding."""
        if mm_embed.dim() == 1:
            mm_embed = mm_embed.unsqueeze(0)
        proj = self.project(mm_embed)
        inputs_embeds, attention_mask, _ = self._assemble_batch([pre_ids], [suf_ids], proj, left_pad=True)

        gen_kw: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "repetition_penalty": float(repetition_penalty),
            "pad_token_id": self.pad_id,
        }
        if do_sample is not None:
            gen_kw["do_sample"] = bool(do_sample)
            if not do_sample:
                # Silence HF warnings when model's default generation_config sets sampling params.
                gen_kw["temperature"] = None
                gen_kw["top_p"] = None
                gen_kw["top_k"] = None

        output_ids = self.llm.generate(**gen_kw)
        text = self.tok.decode(output_ids[0], skip_special_tokens=True)
        return text, int(output_ids.shape[1])

    @torch.no_grad()
    def generate_text_only(
        self,
        input_ids: list[int],
        pred_label_string: str,
        only_obj_mode: str = "clean",
        max_new_tokens: int = 100,
        repetition_penalty: float = 1.1,
        do_sample: bool | None = False,
    ) -> tuple[str, int]:
        """Generate a caption for `ONLY_OBJ` without any multimodal embedding."""
        ids_t = torch.tensor([input_ids], device=self.llm_device, dtype=torch.long)
        attn_t = torch.ones_like(ids_t)
        gen_kw: dict[str, Any] = {
            "input_ids": ids_t,
            "attention_mask": attn_t,
            "max_new_tokens": int(max_new_tokens),
            "repetition_penalty": float(repetition_penalty),
            "pad_token_id": self.pad_id,
        }
        if do_sample is not None:
            gen_kw["do_sample"] = bool(do_sample)
            if not do_sample:
                gen_kw["temperature"] = None
                gen_kw["top_p"] = None
                gen_kw["top_k"] = None

        output_ids = self.llm.generate(**gen_kw)
        n_in = int(ids_t.shape[1])

        if only_obj_mode == "author_buggy":
            # Exact reproduction of `inference_chance.py:138-153` (splits at pred_label, leaking prompt).
            full_text = self.tok.decode(output_ids[0], skip_special_tokens=True)
            if pred_label_string in full_text:
                text = full_text.split(pred_label_string, 1)[1]
            else:
                text = full_text
            for phrase in ("This image depicts", "The image shows", "This image shows", "The image depicts"):
                text = text.replace(phrase, "")
            return text.strip(), max(0, int(output_ids.shape[1]) - n_in)

        new_ids = output_ids[0, n_in:]
        text = self.tok.decode(new_ids, skip_special_tokens=True).strip()
        return text, int(new_ids.shape[0])
