#!/usr/bin/env python
"""End-to-end smoke test on a tiny SYNTHETIC THINGS-EEG2 tree (CPU, < 1 min).

Runs stage 1 -> stage 2 -> (fake stage-3 features) -> stage 4 (both routes, 2 epochs) -> select -> stage 5
-> template captions -> stage 6 (both adapters, with a tiny randomly initialised language model built on the
spot, so nothing is downloaded) -> stage 7 (captions from the test EEG) -> stage 8 (text scores) in a temp dir.
Use it on the OOD VSCode server right after creating the environment, before touching real data.

    python scripts/smoke_test.py            # stage 4 is skipped automatically if torch is missing
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
N_TR_C, K_TR, N_TE = 4, 10, 4
C, T = 63, 250


def make_fake_tree(root: Path, seed: int = 0) -> None:
    from PIL import Image

    rng = np.random.default_rng(seed)
    raw = root / "data/raw/things-eeg2"
    words_tr = [f"thing{i}" for i in range(1, N_TR_C + 1)]
    words_te = [f"other{i}" for i in range(1, N_TE + 1)]
    meta = {"train_img_concepts": [], "train_img_files": [], "test_img_concepts": [], "test_img_files": []}
    for part, words, k, key in (("training_images", words_tr, K_TR, "train"), ("test_images", words_te, 1, "test")):
        for ci, w in enumerate(words, 1):
            cdir = raw / "images/images_set" / part / f"{ci:05d}_{w}"
            cdir.mkdir(parents=True, exist_ok=True)
            for j in range(1, k + 1):
                fn = f"{w}_{j:02d}{'b' if j % 2 else 's'}.jpg"
                Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(cdir / fn)
                meta[f"{key}_img_concepts"].append(cdir.name)
                meta[f"{key}_img_files"].append(fn)
    np.save(raw / "image_metadata.npy", meta, allow_pickle=True)

    eeg = raw / "Preprocessed_data_250Hz/sub-01"
    eeg.mkdir(parents=True, exist_ok=True)
    common = {"ch_names": [f"E{i}" for i in range(C)], "times": np.arange(T) / 250.0}
    np.save(eeg / "preprocessed_eeg_training.npy",
            {"preprocessed_eeg_data": rng.standard_normal((N_TR_C * K_TR, 4, C, T)).astype(np.float32), **common},
            allow_pickle=True)
    np.save(eeg / "preprocessed_eeg_test.npy",
            {"preprocessed_eeg_data": rng.standard_normal((N_TE, 80, C, T)).astype(np.float32), **common},
            allow_pickle=True)


CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|> {{ m['role'] }}\n{{ m['content'] }} <|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|> assistant\n{% endif %}")


def make_tiny_llm(path: Path, texts: list) -> None:
    """A 2-layer GPT-2 with random weights and a whitespace word-level tokenizer with a ChatML-like template."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"])}
    for text in list(texts) + ["system user assistant"]:
        for w in text.split():
            vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>")
    tok.chat_template = CHAT_TEMPLATE
    path.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(path))
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=len(vocab), n_positions=256, n_embd=32, n_layer=2, n_head=2,
                     bos_token_id=vocab["<|im_start|>"], eos_token_id=vocab["<|im_end|>"])
    GPT2LMHeadModel(cfg).save_pretrained(str(path))


def run(cmd, env):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the temp directory")
    ap.add_argument("--skip-stage6", action="store_true", help="stop after stage 5")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="b2l_smoke_"))
    make_fake_tree(tmp)
    env = {**os.environ, "B2L_ROOT": str(tmp)}
    py = sys.executable
    exp = [f"expected.n_train={N_TR_C * K_TR}", f"expected.n_test={N_TE}", f"expected.n_train_concepts={N_TR_C}",
           f"expected.n_test_concepts={N_TE}", "paths.checksums=/nonexistent.json"]
    split_file = tmp / "splits/smoke_split.json"
    s2 = exp + ["split.n_val=10", f"split.split_file={split_file}"]

    run([py, "scripts/stage1_build_manifest.py", "--no-repo-copy", "--set", *exp], env)
    run([py, "scripts/stage2_prepare_eeg.py", "--set", *s2], env)
    run([py, "scripts/stage2_prepare_eeg.py", "--set", *s2[:-2], "split.n_val=10", "split.mode=concept",
         f"split.split_file={tmp / 'splits/smoke_concept.json'}"], env)

    # fake stage-3 features in manifest order
    import pandas as pd

    feat = tmp / "data/features"
    feat.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for part in ("train", "test"):
        man = pd.read_csv(tmp / f"data/processed/sub-01/manifest_{part}.csv")
        np.save(feat / f"clip_vitl14_{part}.npy", rng.standard_normal((len(man), 768)).astype(np.float32))
        (feat / f"clip_vitl14_{part}_files.txt").write_text("\n".join(man["img_relpath"]) + "\n")

    try:
        import torch  # noqa: F401
    except ImportError:
        print("\n[smoke] torch not installed -> stage 4 skipped. Stages 1-2 OK.")
        return 0
    for route in ("contrastive", "mse"):
        run([py, "scripts/stage4_train_align.py", "--config", f"configs/stage4_{route}.yaml", "--set", *s2,
             "train.epochs=2", "train.batch_size=8", "train.device=cpu"], env)
    run([py, "scripts/stage4_select.py"], env)
    run([py, "scripts/stage5_eval_retrieval.py", "--set", *s2, "eval.n_boot=200", "eval.n_perm=200"], env)
    # third variant of stage 4: one encoder, two outputs (retrieval head + separate mapping head)
    run([py, "scripts/stage4_train_align.py", "--config", "configs/stage4_dual.yaml", "--set", *s2,
         "train.epochs=2", "train.batch_size=8", "train.device=cpu", "model.map_head.hidden=32"], env)
    dual_dirs = sorted((tmp / "results/stage4/sub-01").glob("dual_seed*"))
    assert len(dual_dirs) == 1, dual_dirs
    dm = pd.read_csv(dual_dirs[0] / "metrics.csv")
    assert {"val_map_rel_mse", "val_map_cos", "val_mapped_cos", "val_mapped_top5", "val_top5"} <= set(dm.columns), list(dm.columns)
    print(f"[smoke] stage 4 dual: mapping head rel-mse {dm['val_map_rel_mse'].iloc[-1]:.3f}, direction cos {dm['val_map_cos'].iloc[-1]:.3f}")

    if not args.skip_stage6:
        import json

        sys.path.insert(0, str(REPO / "src"))
        from b2l.caption_utils import INSTRUCTION

        run([py, "scripts/stage3_make_captions.py", "--template", "--set", *exp, "captions.name=smoke"], env)
        caps = pd.read_csv(tmp / "data/captions/smoke_train.csv")["caption"].tolist()
        make_tiny_llm(tmp / "tiny_llm", caps + [INSTRUCTION])
        s6 = s2 + ["captions.name=smoke", "adapter.tag=smoke", f"adapter.llm.name={tmp / 'tiny_llm'}",
                   "adapter.llm.dtype=float32", "adapter.llm.device=cpu", "adapter.train.epochs=2",
                   "adapter.train.batch_size=8", "adapter.train.eval_every_steps=2", "adapter.train.warmup_steps=2",
                   "adapter.eval.batch_size=8", "adapter.eval.n_samples=4", "adapter.eval.max_new_tokens=8",
                   "adapter.eval.train_eval_size=10"]
        run([py, "scripts/stage6_train_adapter.py", "--set", *s6], env)
        out6 = tmp / "results/stage6/sub-01/smoke"
        ad = json.loads((out6 / "adapters.json").read_text())
        assert set(ad["adapters"]) == {"contrastive", "mse"}, ad["adapters"].keys()
        for route, a in ad["adapters"].items():
            sm = json.loads((out6 / a["name"] / "summary.json").read_text())
            assert sm["frozen"]["llm_trainable_params"] == 0 and sm["frozen"]["llm_weights_unchanged"], sm["frozen"]
            assert sm["adapter"]["trainable_params"] == 768 * 32 + 32, sm["adapter"]
            assert Path(a["checkpoint_best"]).exists()
            for fn in ("metrics.csv", "steps.csv", "samples.jsonl", "val_captions.csv", "prompt.json", "config.yaml"):
                assert (out6 / a["name"] / fn).exists(), fn
            m = pd.read_csv(out6 / a["name"] / "metrics.csv")
            assert m["val_loss"].notna().all() and len(m) >= 3, m
            print(f"[smoke] stage 6 {route}: val loss {m['val_loss'].iloc[0]:.4f} -> {m['val_loss'].min():.4f} "
                  f"(best step {sm['best_step']}); prompt: {sm['prompt']['rendered']!r}")
        run([py, "scripts/stage6_report.py", "--set", *s6], env)
        # a second call must keep the finished routes instead of retraining them
        run([py, "scripts/stage6_train_adapter.py", "--set", *s6], env)

        # stage 7: captions from the test EEG; a second run of the same tag must be refused
        s7 = s6 + ["generate.batch_size=3", "generate.max_new_tokens=8", "generate.check_hf_generate=4"]
        run([py, "scripts/stage7_generate.py", "--set", *s7], env)
        out7 = tmp / "results/stage7/sub-01/smoke"
        for route, a in ad["adapters"].items():
            cap = pd.read_csv(out7 / a["name"] / "test_captions.csv", keep_default_na=False)
            sm = json.loads((out7 / a["name"] / "summary.json").read_text())
            assert len(cap) == N_TE and set(cap["stop_reason"]) <= {"end_token", "length_limit"}, cap
            assert (cap["n_tokens"] <= 8).all() and sm["text_real"]["n"] == N_TE
            print(f"[smoke] stage 7 {route}: {sm['text_real']['stopped_by_end_token']} of {N_TE} ended by the end token; "
                  f"same as generate(): {sm['decoding']['identical_to_hf_generate']}; e.g. {cap['generated'].iloc[0]!r}")
        assert (out7 / "comparison.md").exists() and (tmp / "results/stage7/sub-01/test_generations.jsonl").exists()
        rc = subprocess.run([py, "scripts/stage7_generate.py", "--set", *s7], cwd=REPO, env=env).returncode
        assert rc == 3, f"second stage-7 run should be refused (exit 3), got {rc}"

        # stage 8: Thought2Text-style scoring of the stage-7 captions (needs rouge + nltk; tiny LM as the judge)
        try:
            import nltk  # noqa: F401
            import rouge  # noqa: F401
        except ImportError:
            print("\n[smoke] rouge / nltk not installed -> stage 8 skipped (bash scripts/setup/06_eval_packages.sh)")
        else:
            s8 = s7 + ["eval8.bertscore.enabled=false", "eval8.clipscore.enabled=false", "eval8.n_boot=200",
                       f"eval8.judge.model_name={tmp / 'tiny_llm'}", "eval8.judge.dtype=float32",
                       "eval8.judge.device=cpu", "eval8.judge.batch_size=5", "eval8.judge.max_new_tokens=4"]
            run([py, "scripts/stage8_evaluate.py", "--set", *s8], env)
            out8 = tmp / "results/stage8/sub-01/smoke"
            per = pd.read_csv(out8 / "per_caption.csv")
            assert len(per) == 8 * N_TE and {"bleu1", "bleu4", "rouge1", "rougeL", "meteor", "fluency"} <= set(per.columns)
            top = per[per["system"] == "anchor:reference"]
            assert (top["rouge1"] > 0.99).all() and (top["bleu1"] > 0.99).all(), top[["rouge1", "bleu1"]]
            for fn in ("metrics_table.md", "paired_stats.md", "final_report.md", "summary.json"):
                assert (out8 / fn).exists(), fn
            print("[smoke] stage 8:\n" + (out8 / "metrics_table.md").read_text())

        # variant: adapter first taught on image vectors, then on EEG (new tag); stages 7 and 8 with --tag
        s6i = [x for x in s6 if not x.startswith("adapter.tag=")] + ["adapter.tag=smoke_img", "adapter.image_pretrain.enabled=true"]
        run([py, "scripts/stage6_train_adapter.py", "--set", *s6i], env)
        adi = json.loads((tmp / "results/stage6/sub-01/smoke_img/adapters.json").read_text())
        assert set(adi["adapters"]) == {"contrastive", "mse"} and adi["image_adapter"]["name"] == "image_clip_vitl14", adi
        smi = json.loads((tmp / "results/stage6/sub-01/smoke_img" / adi["adapters"]["mse"]["name"] / "summary.json").read_text())
        assert smi["init_from"]["name"] == "image_clip_vitl14" and smi["before_training_with_init"]["generation"]["n"] == 10, smi["init_from"]
        run([py, "scripts/stage6_report.py", "--set", *s6i], env)
        run([py, "scripts/stage7_generate.py", "--tag", "smoke_img", "--set", *s7], env)
        gi = json.loads((tmp / "results/stage7/sub-01/smoke_img/generation.json").read_text())
        assert gi["image_upper_bound"]["name"] == "image_clip_vitl14", gi
        try:
            import nltk  # noqa: F401,F811
            import rouge  # noqa: F401,F811
        except ImportError:
            pass
        else:
            s8i = s7 + ["eval8.bertscore.enabled=false", "eval8.clipscore.enabled=false", "eval8.n_boot=200",
                        f"eval8.judge.model_name={tmp / 'tiny_llm'}", "eval8.judge.dtype=float32",
                        "eval8.judge.device=cpu", "eval8.judge.batch_size=5", "eval8.judge.max_new_tokens=4"]
            run([py, "scripts/stage8_evaluate.py", "--tag", "smoke_img", "--set", *s8i], env)
            peri = pd.read_csv(tmp / "results/stage8/sub-01/smoke_img/per_caption.csv")
            assert len(peri) == 9 * N_TE and "upper:image_vector" in set(peri["system"]), peri["system"].unique()
        # variant: adapter trained on picture vectors only (no EEG), 2 soft-prompt vectors, 2 concepts held out
        s6o = [x for x in s6 if not x.startswith("adapter.tag=")] + [
            "adapter.tag=smoke_imgonly", "adapter.routes=[]", "adapter.image_pretrain.enabled=true",
            "adapter.n_soft_tokens=2", "adapter.holdout_concepts.n=2", "adapter.holdout_concepts.gen_per_concept=2"]
        run([py, "scripts/stage6_train_adapter.py", "--set", *s6o], env)
        out6o = tmp / "results/stage6/sub-01/smoke_imgonly"
        ado = json.loads((out6o / "adapters.json").read_text())
        assert ado["adapters"] == {} and ado["image_adapter"]["name"] == "image_clip_vitl14" and ado["n_soft_tokens"] == 2, ado
        smo = json.loads((out6o / "image_clip_vitl14/summary.json").read_text())
        assert smo["adapter"]["n_tokens"] == 2 and smo["adapter"]["trainable_params"] == 768 * 64 + 64, smo["adapter"]
        dv = smo["dev_unseen_concepts"]
        assert dv["n_concepts"] == 2 and dv["n_generated"] == 4 and dv["n_images"] + dv["n_train_left"] == smo["split"]["n_train"], dv
        assert (out6o / "image_clip_vitl14/dev_captions.csv").exists()
        mo = pd.read_csv(out6o / "image_clip_vitl14/metrics.csv")
        assert mo["dev_loss"].notna().all(), mo
        print(f"[smoke] stage 6 picture vectors only: val loss {smo['validation_best']['loss']:.4f}, unseen-concept dev loss {dv['loss']:.4f}")
        run([py, "scripts/stage6_report.py", "--set", *s6o], env)
        # step 0 of the alignment work: existing EEG vectors handed to the picture-vector adapter (no training)
        run([py, "scripts/diag_eeg_to_image_adapter.py", "--adapter-tag", "smoke_imgonly", "--set", *s6o], env)
        dg = sorted((tmp / "results/diag/sub-01").glob("interface_smoke_imgonly__eeg_v*"))
        assert len(dg) == 1, dg
        dv = pd.read_csv(dg[0] / "variants.csv")
        assert {"image", "image_mean", "oracle_knn1_xc", "A_raw", "A_knn5_xc_rescaled", "B_raw"} <= set(dv["variant"]), dv["variant"].tolist()
        assert dv["loss"].notna().all() and "object_named" in dv.columns and (dg[0] / "table.md").exists()
        run([py, "scripts/diag_eeg_to_image_adapter.py", "--adapter-tag", "smoke_imgonly", "--no-generate",
             "--eeg-runs", dual_dirs[0].name, "--label", "dualsmoke", "--set", *s6o], env)
        dv2 = pd.read_csv(tmp / "results/diag/sub-01/interface_smoke_imgonly__eeg_dualsmoke/variants.csv")
        want = {f"{dual_dirs[0].name}_mapped_plain", f"{dual_dirs[0].name}_mapped_a1.0", f"{dual_dirs[0].name}_mapped_knn5_xc_rescaled"}
        assert want <= set(dv2["variant"]) and dv2["loss"].notna().all(), dv2["variant"].tolist()
        run([py, "scripts/stage7_generate.py", "--tag", "smoke_imgonly", "--set", *s7], env)
        go = json.loads((tmp / "results/stage7/sub-01/smoke_imgonly/generation.json").read_text())
        assert set(go["runs"]) == {"image"} and go["image_upper_bound"] is None, go
        capo = pd.read_csv(tmp / "results/stage7/sub-01/smoke_imgonly/image_clip_vitl14/test_captions.csv", keep_default_na=False)
        assert len(capo) == N_TE and "generated_shuffled" in capo.columns, capo.columns
        try:
            import nltk  # noqa: F401,F811
            import rouge  # noqa: F401,F811
        except ImportError:
            pass
        else:
            s8o = s7 + ["eval8.bertscore.enabled=false", "eval8.clipscore.enabled=false", "eval8.n_boot=200",
                        f"eval8.judge.model_name={tmp / 'tiny_llm'}", "eval8.judge.dtype=float32",
                        "eval8.judge.device=cpu", "eval8.judge.batch_size=5", "eval8.judge.max_new_tokens=4"]
            run([py, "scripts/stage8_evaluate.py", "--tag", "smoke_imgonly", "--set", *s8o], env)
            pero = pd.read_csv(tmp / "results/stage8/sub-01/smoke_imgonly/per_caption.csv")
            assert set(pero["system"]) == {"image:real", "image:shuffled", "image:constant", "anchor:reference_shuffled",
                                           "anchor:reference"}, pero["system"].unique()
            rep_o = (tmp / "results/stage8/sub-01/smoke_imgonly/final_report.md").read_text()
            assert "Picture-vector adapter" in rep_o and "Unseen-concept dev set" in rep_o, rep_o[:300]
    print(f"\n[smoke] ALL OK (temp dir {tmp}{'' if args.keep else ', deleting'})")
    if not args.keep:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
