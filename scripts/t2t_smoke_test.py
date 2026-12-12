#!/usr/bin/env python3
"""Synthetic CPU end-to-end smoke test for the Thought2Text reproduction pipeline.

Creates a tiny synthetic CVPR2017 dataset (`eeg_55_95_std.pth`, splits, `_sketch.JPEG`,
`_caption.txt`), a tiny random `GPT2LMHeadModel` + lightweight tokenizer, and runs:
  1. Dataset audit
  2. Stage 1 (ChannelNet + CLIP MSE + CE)
  3. Stage 2 (CLIP image priming) + Stage 3 (EEG adaptation, both `ALL` and `NO_STAGE2`)
  4. Unified 5-variant inference (`ALL`, `NO_STAGE2`, `ONLY_EEG`, `ONLY_OBJ`, `OBJ+RAND_EMB`)
  5. Evaluation (`BLEU`, `ROUGE`, `METEOR`, diagnostics, and Markdown table)
for BOTH `protocol="author"` and `protocol="clean"` in a temporary directory.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

from PIL import Image
import torch
from transformers import GPT2Config, GPT2LMHeadModel

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.t2t.constants import LABEL_MAP, VARIANT_NAMES
from b2l.t2t.dataset import audit_cvpr2017
from b2l.t2t.evaluate import evaluate_infer_directory
from b2l.t2t.infer import run_t2t_infer
from b2l.t2t.train_stage1 import run_t2t_stage1
from b2l.t2t.train_stage23 import run_t2t_stage23


class _MiniTokenizer:
    """Minimal word-level tokenizer with a Qwen-like chat template containing `eos_token`."""

    def __init__(self, words: list[str]):
        specials = ["<|im_start|>", "<|im_end|>", "<unk>"]
        vocab_list = specials + sorted(set(words))
        self.vocab = {w: i for i, w in enumerate(vocab_list)}
        self.id2tok = {i: w for w, i in self.vocab.items()}
        self.eos_token = "<|im_end|>"
        self.eos_token_id = self.vocab["<|im_end|>"]
        self.pad_token = self.eos_token
        self.pad_token_id = self.eos_token_id
        self.unk_token_id = self.vocab["<unk>"]
        self.chat_template = "mini_qwen"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|> {m['role']} {m['content']} <|im_end|>")
        if add_generation_prompt:
            parts.append("<|im_start|> assistant")
        return " ".join(parts)

    def __call__(self, text: str, add_special_tokens=False, truncation=False, max_length=None, return_tensors=None):
        toks = text.split()
        ids = [self.vocab.get(t, self.unk_token_id) for t in toks]
        if truncation and max_length is not None:
            ids = ids[: int(max_length)]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        specials = {self.vocab["<|im_start|>"], self.vocab["<|im_end|>"]}
        out = [self.id2tok.get(int(i), "dog") for i in ids if not (skip_special_tokens and int(i) in specials)]
        return " ".join(out)


def _make_synthetic_cvpr2017(root: Path, n_classes: int = 4, n_imgs_per_cls: int = 3, n_channels: int = 16, t_len: int = 480):
    synsets = list(LABEL_MAP.keys())[:n_classes]
    img_dir = root / "images"
    block_dir = root / "block"
    block_dir.mkdir(parents=True, exist_ok=True)

    images: list[str] = []
    records: list[dict] = []
    gen = torch.Generator().manual_seed(7)

    for c_idx, syn in enumerate(synsets):
        (img_dir / syn).mkdir(parents=True, exist_ok=True)
        label_str = LABEL_MAP[syn]
        for k in range(n_imgs_per_cls):
            img_name = f"{syn}_{k:03d}"
            img_id = len(images)
            images.append(img_name)
            Image.new("RGB", (16, 16), color=(c_idx * 40, 80, 120)).save(img_dir / syn / f"{img_name}_sketch.JPEG")
            Image.new("RGB", (16, 16), color=(c_idx * 40, 80, 120)).save(img_dir / syn / f"{img_name}.JPEG")
            (img_dir / syn / f"{img_name}_caption.txt").write_text(f"A clear photo of a {label_str}.\n", encoding="utf-8")

            for sub in (1, 2):
                # Add a tiny class-correlated offset so Stage 1 learns >chance accuracy on synthetic data.
                eeg = torch.randn(n_channels, t_len, generator=gen) * 0.2 + (c_idx - 1.5) * 0.6
                records.append({"eeg": eeg, "image": img_id, "label": c_idx, "subject": sub})

    # Add 1 short corrupted trial to verify the 450 <= T <= 600 length filter.
    records.append({"eeg": torch.randn(n_channels, 200, generator=gen), "image": 0, "label": 0, "subject": 1})
    bad_idx = len(records) - 1

    torch.save({"dataset": records, "labels": synsets, "images": images}, block_dir / "eeg_55_95_std.pth")
    n_valid = bad_idx
    splits_all = {
        "splits": [
            {
                "train": list(range(0, n_valid - 8)) + [bad_idx],
                "val": list(range(n_valid - 8, n_valid - 4)),
                "test": list(range(n_valid - 4, n_valid)),
            }
        ]
    }
    torch.save(splits_all, block_dir / "block_splits_by_image_all.pth")

    n_sub1 = sum(1 for r in records[:-1] if r["subject"] == 1)
    splits_single = {
        "splits": [
            {
                "train": list(range(0, n_sub1 - 4)),
                "val": list(range(n_sub1 - 4, n_sub1 - 2)),
                "test": list(range(n_sub1 - 2, n_sub1)),
            }
        ]
    }
    torch.save(splits_single, block_dir / "block_splits_by_image_single.pth")

    clip_embs = torch.randn(len(images), 32, generator=gen)
    return block_dir, img_dir, clip_embs, synsets


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="b2l_t2t_smoke_") as tmp:
        root = Path(tmp)
        block_dir, img_dir, clip_embs, synsets = _make_synthetic_cvpr2017(root)

        audit = audit_cvpr2017(
            block_dir / "eeg_55_95_std.pth",
            block_dir / "block_splits_by_image_all.pth",
            img_dir,
            splits_single_path=block_dir / "block_splits_by_image_single.pth",
        )
        assert audit["splits_all"]["train"]["dropped_by_len"] == 1, audit
        assert audit["missing_files"]["sketch_jpeg"] == 0 and audit["missing_files"]["caption_txt"] == 0

        vocab_words = [
            "system", "user", "assistant", "You", "are", "a", "helpful", "assistant.",
            "<image>", "Describe", "this", "image", "in", "one", "sentence:",
            "A", "clear", "photo", "of", "dog.", "cat.", "butterfly.", "horse.",
            "dog", "cat", "butterfly", "horse",
        ]
        tok = _MiniTokenizer(vocab_words)
        gpt_cfg = GPT2Config(
            vocab_size=len(tok.vocab),
            n_positions=256,
            n_embd=32,
            n_layer=2,
            n_head=2,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        llm = GPT2LMHeadModel(gpt_cfg)
        llm.requires_grad_(False)
        llm.eval()

        small_channelnet = {
            "in_channels": 1,
            "temp_channels": 2,
            "out_channels": 4,
            "num_classes": len(synsets),
            "embedding_size": 32,
            "input_width": 440,
            "input_height": 16,
            "num_temp_layers": 2,
            "num_spatial_layers": 2,
            "num_residual_blocks": 1,
            "down_kernel": 3,
            "down_stride": 2,
        }

        for proto in ("author", "clean"):
            s1_cfg = {
                "protocol": proto,
                "experiment": {"output_root": str(root), "name": f"smoke_{proto}", "seed": 42},
                "data": {
                    "eeg_dataset": str(block_dir / "eeg_55_95_std.pth"),
                    "splits_all_path": str(block_dir / "block_splits_by_image_all.pth"),
                    "splits_single_path": str(block_dir / "block_splits_by_image_single.pth"),
                    "image_dir": str(img_dir),
                    "subject": 0,
                    "split_num": 0,
                    "time_low": 20,
                    "time_high": 460,
                    "len_min": 450,
                    "len_max": 600,
                },
                "model": small_channelnet,
                "train": {"device": "cpu", "batch_size": 4, "epochs": 3, "lr": 1e-2, "val_drop_last": False},
            }
            s1_sum = run_t2t_stage1(s1_cfg, clip_embeddings=clip_embs)
            assert Path(s1_sum["checkpoint_best"]).exists()

            s23_cfg = {
                "protocol": proto,
                "experiment": {"output_root": str(root), "tag": "smoke_tag", "seed": 42},
                "data": s1_cfg["data"],
                "stage1": {"checkpoint": s1_sum["checkpoint_best"]},
                "llm": {"name": "tiny/gpt2-smoke", "dtype": "float32", "device": "cpu"},
                "train": {
                    "batch_size": 4,
                    "gradient_accumulation_steps": 1,
                    "epochs_image": 1,
                    "epochs_eeg": 1,
                    "lr": 1e-3,
                    "select_checkpoint": "last",
                },
                "decoding": {"max_new_tokens": 8},
                # Guarantee non-empty Stage 3 in tiny synthetic run even if 3-epoch classifier is still warming up.
                "stage3": {"filter_correct_only": False},
            }
            run_t2t_stage23(s23_cfg, no_stage2=False, llm_and_tok=(llm, tok), clip_embeddings=clip_embs)
            run_t2t_stage23(s23_cfg, no_stage2=True, llm_and_tok=(llm, tok), clip_embeddings=clip_embs)
            inf_sum = run_t2t_infer(s23_cfg, variants=VARIANT_NAMES, llm_and_tok=(llm, tok))
            assert set(inf_sum["variants"].keys()) == set(VARIANT_NAMES)

            infer_dir = root / "results" / "t2t" / "smoke_tag" / "gpt2-smoke" / proto / "all" / "infer"
            eval_dir = root / "results" / "t2t" / "smoke_tag" / "gpt2-smoke" / proto / "all" / "eval"
            ev_sum = evaluate_infer_directory(
                infer_dir,
                eval_dir,
                title=f"Smoke ({proto})",
                variants=VARIANT_NAMES,
                compute_bert=False,
                judge_mode="none",
            )
            assert set(ev_sum["variants"].keys()) == set(VARIANT_NAMES)
            assert (eval_dir / "comparison.md").exists()
            print(f"[OK] smoke protocol={proto}: variants={list(ev_sum['variants'].keys())}")

    print("t2t_smoke_test PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
