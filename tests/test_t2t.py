"""Unit tests for the Thought2Text reproduction package (`src/b2l/t2t/`)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.config import load_config
from b2l.t2t.channelnet import ChannelNetConfig, ChannelNetEncoder
from b2l.t2t.constants import AUTHOR_ID2LABEL, LABEL_MAP, VARIANT_NAMES, has_prompt_leak, is_refusal, mentions_object
from b2l.t2t.dataset import (
    CVPR2017TrialDataset,
    audit_cvpr2017,
    build_stage3_dataset,
    load_raw_cvpr2017,
    load_split_indices,
    slice_eeg,
)
from b2l.t2t.evaluate import judge_scores_openai
from b2l.t2t.infer import _make_random_embedding
from b2l.t2t.projector_lm import (
    IGNORE_INDEX,
    Thought2TextProjectorLM,
    build_inference_prompt,
    build_training_example,
)
from b2l.t2t.protocol import resolve_protocol


class _QwenLikeTokenizer:
    """Tokenizer whose chat template embeds `eos_token` (`<|im_end|>`) after every role turn."""

    def __init__(self):
        words = [
            "<|im_start|>", "<|im_end|>", "<unk>",
            "system", "user", "assistant",
            "You", "are", "a", "helpful", "assistant.",
            "<image>", "dog", "cat", "piano",
            "Describe", "this", "image", "in", "one", "sentence:",
            "A", "brown", "runs", "outside.", "wooden", "plays", "softly.",
        ]
        self.vocab = {w: i for i, w in enumerate(words)}
        self.id2tok = {i: w for w, i in self.vocab.items()}
        self.eos_token = "<|im_end|>"
        self.eos_token_id = self.vocab["<|im_end|>"]
        self.pad_token = self.eos_token
        self.pad_token_id = self.eos_token_id
        self.unk_token_id = self.vocab["<unk>"]
        self.chat_template = "qwen_like"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = [f"<|im_start|> {m['role']} {m['content']} <|im_end|>" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|> assistant")
        return " ".join(parts)

    def __call__(self, text: str, add_special_tokens=False, truncation=False, max_length=None, return_tensors=None):
        ids = [self.vocab.get(w, self.unk_token_id) for w in text.split()]
        if truncation and max_length is not None:
            ids = ids[: int(max_length)]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        specials = {self.vocab["<|im_start|>"], self.vocab["<|im_end|>"]}
        return " ".join(self.id2tok.get(int(i), "dog") for i in ids if not (skip_special_tokens and int(i) in specials))


def test_constants_and_diagnostics():
    assert len(LABEL_MAP) == 40 and len(AUTHOR_ID2LABEL) == 40
    assert set(LABEL_MAP.values()) == set(AUTHOR_ID2LABEL.values())
    assert mentions_object("A cute clownfish swims near coral.", "clownfish or fish")
    assert mentions_object("Two pandas eating bamboo.", "panda or pandas")
    assert not mentions_object("A red car parked outside.", "cat")
    assert is_refusal("I'm sorry, but as a text-based AI I don't have access to any image.")
    assert not is_refusal("A brown dog sits on grass.")
    assert has_prompt_leak("Describe this image in one sentence: a wooden piano.")
    assert not has_prompt_leak("A wooden piano in a bright room.")


def test_channelnet_default_dimensions():
    model = ChannelNetEncoder(ChannelNetConfig())
    model.eval()
    x = torch.randn(2, 1, 128, 440)
    emb, logits = model(x)
    assert emb.shape == (2, 512)
    assert logits.shape == (2, 40)


def test_slice_and_dataset_filter(tmp_path: Path):
    eeg = torch.arange(128 * 500, dtype=torch.float32).reshape(128, 500)
    sliced = slice_eeg(eeg, 20, 460)
    assert sliced.shape == (1, 128, 440)
    assert float(sliced[0, 0, 0]) == 20.0

    # Build minimal synthetic CVPR2017 files on disk.
    synsets = list(LABEL_MAP.keys())[:2]
    img_dir = tmp_path / "images"
    images = []
    records = []
    for c_idx, syn in enumerate(synsets):
        (img_dir / syn).mkdir(parents=True)
        nm = f"{syn}_001"
        images.append(nm)
        Image.new("RGB", (8, 8)).save(img_dir / syn / f"{nm}_sketch.JPEG")
        Image.new("RGB", (8, 8)).save(img_dir / syn / f"{nm}.JPEG")
        (img_dir / syn / f"{nm}_caption.txt").write_text(f"<s>A {LABEL_MAP[syn]}.</s>\n", encoding="utf-8")
        records.append({"eeg": torch.zeros(16, 480), "image": c_idx, "label": c_idx, "subject": 1})
    records.append({"eeg": torch.zeros(16, 300), "image": 0, "label": 0, "subject": 1})  # too short

    eeg_p = tmp_path / "eeg.pth"
    sp_p = tmp_path / "splits.pth"
    torch.save({"dataset": records, "labels": synsets, "images": images}, eeg_p)
    torch.save({"splits": [{"train": [0, 1, 2], "val": [0], "test": [1]}]}, sp_p)

    audit = audit_cvpr2017(eeg_p, sp_p, img_dir)
    assert audit["splits_all"]["train"] == {"kept": 2, "dropped_by_len": 1}
    assert audit["missing_files"]["sketch_jpeg"] == 0

    raw = load_raw_cvpr2017(eeg_p, subject=0)
    kept, dropped = load_split_indices(raw, sp_p, "train")
    assert kept == [0, 1] and dropped == 1
    ds = CVPR2017TrialDataset(raw, kept, img_dir)
    assert ds[0]["caption"] == f"A {LABEL_MAP[synsets[0]]}."

    # Verify Stage-3 Filter keeps only classifier-correct examples.
    class _AlwaysZeroEncoder(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            logits = torch.zeros(b, 2)
            logits[:, 0] = 5.0
            return torch.ones(b, 8), logits

    id2label = {0: LABEL_MAP[synsets[0]], 1: LABEL_MAP[synsets[1]]}
    f_ds, stats = build_stage3_dataset(ds, _AlwaysZeroEncoder(), id2label, torch.device("cpu"), filter_correct_only=True)
    assert stats["n_total"] == 2 and stats["n_correct"] == 1 and stats["n_kept"] == 1 and len(f_ds) == 1
    all_ds, stats_all = build_stage3_dataset(ds, _AlwaysZeroEncoder(), id2label, torch.device("cpu"), filter_correct_only=False)
    assert stats_all["n_kept"] == 2 and len(all_ds) == 2


def test_author_vs_clean_tokenization_and_loss_masking():
    tok = _QwenLikeTokenizer()
    author = resolve_protocol({"protocol": "author"})
    clean = resolve_protocol({"protocol": "clean"})

    ex_a = build_training_example(tok, "dog", "A brown dog runs outside.", author, model_name="Qwen/Qwen2.5-7B-Instruct")
    ex_c = build_training_example(tok, "dog", "A brown dog runs outside.", clean, model_name="Qwen/Qwen2.5-7B-Instruct")

    # Author's eos==pad slice drops `<|im_end|>` count tokens from the front of prefix and suffix (truncating `dog`!).
    assert ex_a["audit"].author_truncated_prefix_tokens == 1
    assert ex_a["audit"].author_truncated_suffix_tokens == 2
    assert tok.vocab["dog"] not in ex_a["suf_ids"][:2]
    # Author computes loss over prompt tokens (no IGNORE_INDEX in pre_labels / suf_labels).
    assert all(x != IGNORE_INDEX for x in ex_a["pre_labels"])
    assert all(x != IGNORE_INDEX for x in ex_a["suf_labels"])

    # Clean preserves `dog` at the start of suffix and masks all prompt tokens with IGNORE_INDEX.
    assert ex_c["audit"].author_truncated_prefix_tokens == 0
    assert ex_c["audit"].author_truncated_suffix_tokens == 0
    assert ex_c["suf_ids"][0] == tok.vocab["dog"]
    assert all(x == IGNORE_INDEX for x in ex_c["pre_labels"])
    non_ignored = [x for x in ex_c["suf_labels"] if x != IGNORE_INDEX]
    assert non_ignored[0] == tok.vocab["A"] and non_ignored[-1] == tok.eos_token_id


def test_only_obj_prompt_leak_and_random_embedding_modes():
    tok = _QwenLikeTokenizer()
    gpt = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tok.vocab),
            n_positions=128,
            n_embd=16,
            n_layer=1,
            n_head=2,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    )
    gpt.eval()
    wrapper = Thought2TextProjectorLM(gpt, tok, embed_dim=8)

    author = resolve_protocol({"protocol": "author"})
    clean = resolve_protocol({"protocol": "clean"})

    pa = build_inference_prompt(tok, "ONLY_OBJ", "dog", author)
    pc = build_inference_prompt(tok, "ONLY_OBJ", "dog", clean)
    assert "<image>" in pa["rendered"] and "<image>" not in pc["rendered"]

    txt_a, _ = wrapper.generate_text_only(pa["input_ids"], "dog", only_obj_mode="author_buggy", max_new_tokens=4, do_sample=False)
    txt_c, _ = wrapper.generate_text_only(pc["input_ids"], "dog", only_obj_mode="clean", max_new_tokens=4, do_sample=False)
    assert has_prompt_leak(txt_a)
    assert not has_prompt_leak(txt_c)

    # Check random embedding modes.
    emb = torch.randn(16) * 3.0
    g = torch.Generator().manual_seed(0)
    r_unif = _make_random_embedding(emb, "uniform_0_1", None, g)
    assert float(r_unif.min()) >= 0.0 and float(r_unif.max()) <= 1.0
    stats = {"mean": [0.0] * 16, "std": [1.0] * 16, "mean_l2_norm": 12.0}
    r_gauss = _make_random_embedding(emb, "matched_norm_gaussian", stats, g)
    assert float(r_gauss.norm()) == pytest.approx(12.0, rel=1e-4)


def test_openai_judge_order_and_cache_resume(tmp_path: Path):
    calls: list[str] = []

    class _FakeCompletions:
        def create(self, model, messages, **kwargs):
            content = messages[0]["content"]
            calls.append(content)
            # Return distinct deterministic scores per input sentence so order bugs would be caught immediately.
            score = 5 if "apple" in content else 2
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f'{{"fluency": {score}, "adequacy": {score}}}'))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cache = tmp_path / "gpt4o.jsonl"
    refs = ["An apple.", "A banana.", "An apple."]
    cands = ["An apple.", "A chair.", "An apple."]

    flu, ade = judge_scores_openai(refs, cands, max_workers=2, cache_jsonl=cache, client=fake_client)
    assert flu.tolist() == [5.0, 2.0, 5.0]
    assert ade.tolist() == [5.0, 2.0, 5.0]
    assert len(calls) == 3

    # Second call should read 100% from cache with zero new API calls.
    flu2, ade2 = judge_scores_openai(refs, cands, max_workers=2, cache_jsonl=cache, client=fake_client)
    assert flu2.tolist() == [5.0, 2.0, 5.0] and ade2.tolist() == [5.0, 2.0, 5.0]
    assert len(calls) == 3


def test_all_t2t_yaml_configs_load(monkeypatch):
    monkeypatch.setenv("B2L_ROOT", "/tmp/fake_b2l_root")
    cfg_dir = REPO / "configs" / "t2t"
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) >= 10
    for y in yamls:
        cfg = load_config(y)
        assert cfg["experiment"]["output_root"] == "/tmp/fake_b2l_root"
        if "protocol" in cfg:
            proto = resolve_protocol(cfg)
            assert proto["name"] in ("author", "clean")
    assert set(VARIANT_NAMES) == {"ALL", "NO_STAGE2", "ONLY_EEG", "ONLY_OBJ", "OBJ+RAND_EMB"}


def test_resume_skips_finished_units_and_continues_inference(tmp_path: Path):
    """`--resume`: finished units are recognised, a changed setting is not, and a cut-off inference run
    continues to exactly the captions of an uninterrupted run (also for sampled and random-embedding variants)."""
    import importlib.util
    import json
    import shutil

    import pandas as pd

    from b2l.t2t.infer import run_t2t_infer
    from b2l.t2t.resume import eval_done, stage1_done, stage23_done, write_stage1_key
    from b2l.t2t.evaluate import evaluate_infer_directory
    from b2l.t2t.train_stage1 import run_t2t_stage1
    from b2l.t2t.train_stage23 import run_t2t_stage23

    spec = importlib.util.spec_from_file_location("t2t_smoke", REPO / "scripts" / "t2t_smoke_test.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    root = tmp_path
    block_dir, img_dir, clip_embs, synsets = smoke._make_synthetic_cvpr2017(root)
    words = ["system", "user", "assistant", "You", "are", "a", "helpful", "assistant.", "<image>", "Describe", "this",
             "image", "in", "one", "sentence:", "A", "clear", "photo", "of", "dog.", "cat.", "butterfly.", "horse.",
             "dog", "cat", "butterfly", "horse"]
    tok = smoke._MiniTokenizer(words)
    torch.manual_seed(0)
    llm = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok.vocab), n_positions=256, n_embd=32, n_layer=2, n_head=2,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    llm.requires_grad_(False)
    llm.eval()
    data = {
        "eeg_dataset": str(block_dir / "eeg_55_95_std.pth"),
        "splits_all_path": str(block_dir / "block_splits_by_image_all.pth"),
        "splits_single_path": str(block_dir / "block_splits_by_image_single.pth"),
        "image_dir": str(img_dir), "subject": 0, "split_num": 0,
        "time_low": 20, "time_high": 460, "len_min": 450, "len_max": 600,
    }
    s1_cfg = {
        "protocol": "clean",
        "experiment": {"output_root": str(root), "name": "resume_s1", "seed": 42},
        "data": data,
        "model": {"in_channels": 1, "temp_channels": 2, "out_channels": 4, "num_classes": len(synsets),
                  "embedding_size": 32, "input_width": 440, "input_height": 16, "num_temp_layers": 2,
                  "num_spatial_layers": 2, "num_residual_blocks": 1, "down_kernel": 3, "down_stride": 2},
        "train": {"device": "cpu", "batch_size": 4, "epochs": 2, "lr": 1e-2, "val_drop_last": False},
    }
    assert stage1_done(s1_cfg) is None
    s1_sum = run_t2t_stage1(s1_cfg, clip_embeddings=clip_embs)
    assert stage1_done(s1_cfg) is None                      # no marker yet: the script writes it after a full run
    write_stage1_key(s1_cfg)
    assert stage1_done(s1_cfg)["name"] == "resume_s1"
    changed = {**s1_cfg, "train": {**s1_cfg["train"], "lr": 5e-3}}
    assert stage1_done(changed) is None

    cfg = {
        "protocol": "clean",
        "experiment": {"output_root": str(root), "tag": "resume_tag", "seed": 42},
        "data": data,
        "stage1": {"checkpoint": s1_sum["checkpoint_best"]},
        "llm": {"name": "tiny/gpt2-resume", "dtype": "float32", "device": "cpu"},
        "train": {"batch_size": 4, "gradient_accumulation_steps": 1, "epochs_image": 1, "epochs_eeg": 1,
                  "lr": 1e-3, "select_checkpoint": "last"},
        # sampled ablations, as in the author protocol with an LLM whose default generation config samples
        "decoding": {"max_new_tokens": 8, "ablation_do_sample": True},
    }
    assert stage23_done(cfg, subject=0, no_stage2=False) is None
    run_t2t_stage23(cfg, no_stage2=False, llm_and_tok=(llm, tok), clip_embeddings=clip_embs)
    assert stage23_done(cfg, subject=0, no_stage2=False)["mode"] == "all"
    assert stage23_done(cfg, subject=0, no_stage2=True) is None            # the other mode is a separate unit
    assert stage23_done(cfg, subject=1, no_stage2=False) is None           # and so is another subject
    assert stage23_done({**cfg, "train": {**cfg["train"], "lr": 5e-4}}, subject=0, no_stage2=False) is None
    assert stage23_done({**cfg, "protocol": "author"}, subject=0, no_stage2=False) is None
    run_t2t_stage23(cfg, no_stage2=True, llm_and_tok=(llm, tok), clip_embeddings=clip_embs)
    assert stage23_done(cfg, subject=0, no_stage2=True)["mode"] == "no_stage2"

    infer_dir = root / "results" / "t2t" / "resume_tag" / "gpt2-resume" / "clean" / "all" / "infer"
    # reference 1: the unchanged code path (no resume)
    run_t2t_infer(cfg, variants=VARIANT_NAMES, llm_and_tok=(llm, tok))
    plain = {v: pd.read_csv(infer_dir / f"{v}.csv") for v in VARIANT_NAMES}
    assert not list(infer_dir.glob("*.done.json")) and not list(infer_dir.glob("*.partial.jsonl"))
    shutil.rmtree(infer_dir)
    # reference 2: an uninterrupted run in resume mode
    full_sum = run_t2t_infer(cfg, variants=VARIANT_NAMES, llm_and_tok=(llm, tok), resume=True)
    full = {v: pd.read_csv(infer_dir / f"{v}.csv") for v in VARIANT_NAMES}
    for v in ("ALL", "NO_STAGE2"):                                         # greedy variants: identical to the plain run
        assert full[v]["Generated Caption"].tolist() == plain[v]["Generated Caption"].tolist()
    n = len(full["ALL"])
    assert n >= 3 and not list(infer_dir.glob("*.partial.jsonl"))

    # a second call skips everything (no generation: the LLM is not even needed)
    again = run_t2t_infer(cfg, variants=VARIANT_NAMES, llm_and_tok=(None, tok), resume=True)
    assert again["variants"] == full_sum["variants"]

    # cut every variant off after two rows, then continue
    for v in VARIANT_NAMES:
        done = json.loads((infer_dir / f"{v}.done.json").read_text())
        rows = json.loads(full[v].head(2).to_json(orient="records"))
        (infer_dir / f"{v}.partial.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in [{"key": done["key"]}] + [{"row": r} for r in rows])
            + '{"row": {"Generated Capt',                                  # a line cut off mid-write
            encoding="utf-8",
        )
        (infer_dir / f"{v}.done.json").unlink()
        (infer_dir / f"{v}.csv").unlink()
    cont = run_t2t_infer(cfg, variants=VARIANT_NAMES, llm_and_tok=(llm, tok), resume=True)
    for v in VARIANT_NAMES:
        got = pd.read_csv(infer_dir / f"{v}.csv")
        assert got["Generated Caption"].tolist() == full[v]["Generated Caption"].tolist(), v
        assert got["Predicted object"].tolist() == full[v]["Predicted object"].tolist()
        assert cont["variants"][v]["resumed_rows"] == 2 and cont["variants"][v]["n"] == n

    # a different projector invalidates the finished variant
    ckpt = root / "checkpoints" / "t2t" / "resume_tag" / "gpt2-resume" / "clean" / "all" / "all" / "projector_last.pt"
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    blob["created"] = "changed"
    torch.save(blob, ckpt)
    redo = run_t2t_infer(cfg, variants=["ALL", "NO_STAGE2"], llm_and_tok=(llm, tok), resume=True)
    assert redo["variants"]["ALL"]["resumed_rows"] == 0                    # recomputed from the first row
    assert redo["variants"]["NO_STAGE2"] == cont["variants"]["NO_STAGE2"]  # its projector is unchanged: skipped

    eval_dir = infer_dir.parent / "eval"
    assert eval_done(infer_dir, eval_dir, VARIANT_NAMES, "none", False) is None
    evaluate_infer_directory(infer_dir, eval_dir, title="resume", variants=VARIANT_NAMES, compute_bert=False,
                             judge_mode="none")
    assert set(eval_done(infer_dir, eval_dir, VARIANT_NAMES, "none", False)["variants"]) == set(VARIANT_NAMES)
    assert eval_done(infer_dir, eval_dir, VARIANT_NAMES, "phi4", False) is None
    os.utime(infer_dir / "ALL.csv", (10**10, 10**10))                       # predictions newer than the evaluation
    assert eval_done(infer_dir, eval_dir, VARIANT_NAMES, "none", False) is None


def test_resume_continues_training_from_the_last_finished_epoch(tmp_path: Path, monkeypatch):
    """A Stage-1 or projector run cut off between epochs continues to the same result as an uninterrupted run."""
    import importlib.util

    import b2l.t2t.train_stage1 as ts1
    import b2l.t2t.train_stage23 as ts23

    spec = importlib.util.spec_from_file_location("t2t_smoke", REPO / "scripts" / "t2t_smoke_test.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    def build(root: Path):
        torch.manual_seed(0)
        block_dir, img_dir, clip_embs, synsets = smoke._make_synthetic_cvpr2017(root)
        data = {
            "eeg_dataset": str(block_dir / "eeg_55_95_std.pth"),
            "splits_all_path": str(block_dir / "block_splits_by_image_all.pth"),
            "splits_single_path": str(block_dir / "block_splits_by_image_single.pth"),
            "image_dir": str(img_dir), "subject": 0, "split_num": 0,
            "time_low": 20, "time_high": 460, "len_min": 450, "len_max": 600,
        }
        s1_cfg = {
            "protocol": "author",                                # author protocol: shuffled validation loader
            "experiment": {"output_root": str(root), "name": "s1", "seed": 42},
            "data": data,
            "model": {"in_channels": 1, "temp_channels": 2, "out_channels": 4, "num_classes": len(synsets),
                      "embedding_size": 32, "input_width": 440, "input_height": 16, "num_temp_layers": 2,
                      "num_spatial_layers": 2, "num_residual_blocks": 1, "down_kernel": 3, "down_stride": 2},
            "train": {"device": "cpu", "batch_size": 4, "epochs": 4, "lr": 1e-2, "val_drop_last": False},
        }
        return s1_cfg, clip_embs, synsets

    class Cut(Exception):
        pass

    def cut_after(module, name, n_calls):
        real = getattr(module, name)
        seen = {"n": 0}

        def wrapped(*a, **k):
            seen["n"] += 1
            if seen["n"] > n_calls:
                raise Cut()
            return real(*a, **k)

        monkeypatch.setattr(module, name, wrapped)
        return real

    # ---- Stage 1: uninterrupted (no resume) vs cut during epoch 3 and continued
    ref_cfg, ref_clip, synsets = build(tmp_path / "ref")
    ref = ts1.run_t2t_stage1(ref_cfg, clip_embeddings=ref_clip)
    cfg, clip, _ = build(tmp_path / "cut")
    real = cut_after(ts1, "evaluate_stage1", 2)                  # validation of epochs 1 and 2 succeeds
    with pytest.raises(Cut):
        ts1.run_t2t_stage1(cfg, clip_embeddings=clip, resume=True)
    monkeypatch.setattr(ts1, "evaluate_stage1", real)
    state = tmp_path / "cut" / "checkpoints" / "t2t" / "stage1" / "s1" / "resume_state.pt"
    assert state.exists()
    out = ts1.run_t2t_stage1(cfg, clip_embeddings=clip, resume=True)
    assert not state.exists()
    assert out["best_epoch"] == ref["best_epoch"] and out["best_val"] == ref["best_val"] and out["test"] == ref["test"]
    a = torch.load(ref["checkpoint_last"], weights_only=False)["model"]
    b = torch.load(out["checkpoint_last"], weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    ref_rows = (tmp_path / "ref" / "results" / "t2t" / "stage1" / "s1" / "metrics.csv").read_text()
    assert (tmp_path / "cut" / "results" / "t2t" / "stage1" / "s1" / "metrics.csv").read_text() == ref_rows

    # ---- Stage 2/3: same comparison for the projector (3 EEG epochs, cut during epoch 2)
    words = ["system", "user", "assistant", "You", "are", "a", "helpful", "assistant.", "<image>", "Describe", "this",
             "image", "in", "one", "sentence:", "A", "clear", "photo", "of", "dog.", "cat.", "butterfly.", "horse.",
             "dog", "cat", "butterfly", "horse"]
    tok = smoke._MiniTokenizer(words)
    torch.manual_seed(0)
    llm = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok.vocab), n_positions=256, n_embd=32, n_layer=2, n_head=2,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    llm.requires_grad_(False)
    llm.eval()

    def s23(s1_cfg, s1_sum):
        return {
            "protocol": "author",
            "experiment": {"output_root": s1_cfg["experiment"]["output_root"], "tag": "tag", "seed": 42},
            "data": s1_cfg["data"],
            "stage1": {"checkpoint": s1_sum["checkpoint_best"]},
            "llm": {"name": "tiny/gpt2-resume", "dtype": "float32", "device": "cpu"},
            "train": {"batch_size": 4, "gradient_accumulation_steps": 2, "epochs_image": 2, "epochs_eeg": 3,
                      "lr": 1e-3, "select_checkpoint": "last"},
            "stage3": {"filter_correct_only": False},
        }

    # reference: an uninterrupted run in resume mode (in this mode the Stage-3 data do not depend on whether
    # Stage 2 was trained in the same call or loaded from its cache)
    ref_sum = ts23.run_t2t_stage23(s23(ref_cfg, ref), llm_and_tok=(llm, tok), clip_embeddings=ref_clip, resume=True)
    cut_cfg = s23(cfg, out)
    # calls: stage 2 -> init + 2 epochs (3), stage 3 -> init + epoch 1 (2); the 6th call (stage-3 epoch 2) is cut
    real = cut_after(ts23, "_eval_projector", 5)
    with pytest.raises(Cut):
        ts23.run_t2t_stage23(cut_cfg, llm_and_tok=(llm, tok), clip_embeddings=clip, resume=True)
    monkeypatch.setattr(ts23, "_eval_projector", real)
    ck = tmp_path / "cut" / "checkpoints" / "t2t" / "tag" / "gpt2-resume" / "author"
    assert (ck / "all" / "all" / "resume_state_stage3.pt").exists() and (ck / "stage2_shared" / "projector_last.pt").exists()
    cut_sum = ts23.run_t2t_stage23(cut_cfg, llm_and_tok=(llm, tok), clip_embeddings=clip, resume=True)
    assert not (ck / "all" / "all" / "resume_state_stage3.pt").exists()
    assert cut_sum["stage2"]["reused_from"] is not None          # Stage 2 was finished before the cut: reused
    strip = lambda h: [{k: (None if v != v else v) for k, v in r.items()} for r in h]  # NaN -> None
    assert strip(cut_sum["stage3"]["history"]) == strip(ref_sum["stage3"]["history"])
    a = torch.load(ref_sum["checkpoint_last"], weights_only=False)["mm_proj"]
    b = torch.load(cut_sum["checkpoint_last"], weights_only=False)["mm_proj"]
    assert all(torch.equal(a[k], b[k]) for k in a)

    # ---- cut inside Stage 2 (during its second epoch): continues, and ends with the same Stage-2 projector
    cfg3, clip3, _ = build(tmp_path / "cut2")
    s1_3 = ts1.run_t2t_stage1(cfg3, clip_embeddings=clip3)
    real = cut_after(ts23, "_eval_projector", 2)
    with pytest.raises(Cut):
        ts23.run_t2t_stage23(s23(cfg3, s1_3), llm_and_tok=(llm, tok), clip_embeddings=clip3, resume=True)
    monkeypatch.setattr(ts23, "_eval_projector", real)
    ck3 = tmp_path / "cut2" / "checkpoints" / "t2t" / "tag" / "gpt2-resume" / "author"
    assert (ck3 / "stage2_shared" / "resume_state_stage2.pt").exists()
    sum3 = ts23.run_t2t_stage23(s23(cfg3, s1_3), llm_and_tok=(llm, tok), clip_embeddings=clip3, resume=True)
    assert not (ck3 / "stage2_shared" / "resume_state_stage2.pt").exists()
    a = torch.load(ck / "stage2_shared" / "projector_last.pt", weights_only=False)["mm_proj"]
    b = torch.load(ck3 / "stage2_shared" / "projector_last.pt", weights_only=False)["mm_proj"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert strip(sum3["stage3"]["history"]) == strip(ref_sum["stage3"]["history"])


def test_single_split_picture_alignment_removes_overlap_with_all_split(tmp_path: Path):
    """Record file laid out like the real one: subject blocks with the same picture order, the single-subject
    split = first K records of the first block, and one subject with missing records. Read by position, that
    subject's test trials land on pictures of the all-subject train part; read by picture they do not."""
    from b2l.t2t.dataset import load_raw_cvpr2017, load_split_indices
    from b2l.t2t.protocol import resolve_protocol

    n_pic, k = 40, 20
    gen = torch.Generator().manual_seed(3)
    part_of_picture = ["train"] * n_pic
    for p in torch.randperm(n_pic, generator=gen)[:16].tolist()[:8]:
        part_of_picture[p] = "val"
    for p in torch.randperm(n_pic, generator=torch.Generator().manual_seed(4)).tolist():
        if part_of_picture[p] == "train" and part_of_picture.count("test") < 8:
            part_of_picture[p] = "test"
    missing = {2: {3, 7, 11}}                                   # subject 2 lacks three early trials
    records = []
    for sub in (4, 2, 6):                                        # blocks; the first block is complete
        for p in range(n_pic):
            if p in missing.get(sub, ()):
                continue
            records.append({"eeg": torch.zeros(2, 480), "image": p, "label": p % 4, "subject": sub})
    block = tmp_path / "block"
    block.mkdir()
    torch.save({"dataset": records, "labels": ["a", "b", "c", "d"], "images": [f"n0_{p}" for p in range(n_pic)]},
               block / "eeg.pth")
    split_all = {n: [i for i, r in enumerate(records) if part_of_picture[r["image"]] == n] for n in NAMES3}
    split_single = {n: [i for i in range(k) if part_of_picture[records[i]["image"]] == n] for n in NAMES3}
    torch.save({"splits": [split_all]}, block / "all.pth")
    torch.save({"splits": [split_single]}, block / "single.pth")

    def parts(sub, align):
        raw = load_raw_cvpr2017(block / "eeg.pth", subject=sub)
        out = {}
        for n in NAMES3:
            idx, _ = load_split_indices(raw, block / "single.pth", n, align=align)
            out[n] = [raw.records[i]["image"] for i in idx]
        return out

    for sub in (4, 6):                                           # complete subjects: both readings agree
        assert parts(sub, "position") == parts(sub, "picture")
        assert all(part_of_picture[p] == n for n, ps in parts(sub, "picture").items() for p in ps)

    by_pos, by_pic = parts(2, "position"), parts(2, "picture")
    leaked = [p for p in by_pos["test"] if part_of_picture[p] != "test"]
    assert leaked, "the positional reading should drift for the subject with missing records"
    assert all(part_of_picture[p] == n for n, ps in by_pic.items() for p in ps)        # no part leaves its all-split part
    wanted = {n: [records[i]["image"] for i in split_single[n]] for n in NAMES3}
    assert all(by_pic[n] == [p for p in wanted[n] if p not in missing[2]] for n in NAMES3)   # same pictures, minus missing

    assert resolve_protocol({"protocol": "author"})["splits"]["single_split_align"] == "position"
    assert resolve_protocol({"protocol": "clean"})["splits"]["single_split_align"] == "picture"
    assert resolve_protocol({"protocol": "author", "splits": {"single_split_align": "picture"}})["splits"] == {
        "single_split_align": "picture"}
    with pytest.raises(ValueError):
        load_split_indices(load_raw_cvpr2017(block / "eeg.pth", subject=2), block / "single.pth", "test", align="x")


NAMES3 = ("train", "val", "test")
