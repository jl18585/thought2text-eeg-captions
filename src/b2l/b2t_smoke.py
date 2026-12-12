"""Synthetic end-to-end run of the unified protocol (CPU, about a minute, nothing downloaded).

Builds a tiny fake THINGS-EEG2 tree, then runs the real entry points: stages 1, 2, 4 (three targets),
selection, vector caches, layer selection, the caption experiments (no label / label / frozen adapter /
intermediate layer), and the unified evaluation with a toy language model. The numbers mean nothing; the run
checks that every step produces its files and that the data-scope rules hold:

    - adapter training reads no test array
    - generation writes captions without reading test references
    - true labels reach only the declared reference system
    - a second generation for the same tag and experiment is refused
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT

N_TR_C, N_TE, N_VAL = 12, 6, 20


def _run(cmd: list[str], env: dict, expect: int = 0) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
    if rc != expect:
        raise RuntimeError(f"exit code {rc}, expected {expect}: {' '.join(cmd)}")


def run_smoke(keep: str | None = None) -> int:
    spec = importlib.util.spec_from_file_location("b2l_smoke_base", REPO_ROOT / "scripts" / "smoke_test.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.N_TR_C, base.N_TE = N_TR_C, N_TE
    tmp = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="b2t_smoke_"))
    tmp.mkdir(parents=True, exist_ok=True)
    base.make_fake_tree(tmp)
    env = {**os.environ, "B2L_ROOT": str(tmp)}
    py = sys.executable
    n_tr = N_TR_C * base.K_TR
    exp = [f"expected.n_train={n_tr}", f"expected.n_test={N_TE}", f"expected.n_train_concepts={N_TR_C}",
           f"expected.n_test_concepts={N_TE}", "paths.checksums=/nonexistent.json"]
    split = [f"split.n_val={N_VAL}", "split.mode=concept", f"split.split_file={tmp / 'splits/smoke_concept.json'}"]
    _run([py, "scripts/stage1_build_manifest.py", "--no-repo-copy", "--set", *exp], env)
    _run([py, "scripts/stage2_prepare_eeg.py", "--set", *exp, *split], env)

    feat = tmp / "data/features"
    feat.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for name, dim in (("clip_vitl14", 768), ("clip_vitl14_l10", 1024), ("clip_vitl14_l14", 1024)):
        for part in ("train", "test"):
            man = pd.read_csv(tmp / f"data/processed/sub-01/manifest_{part}.csv")
            np.save(feat / f"{name}_{part}.npy", rng.standard_normal((len(man), dim)).astype(np.float32))
            (feat / f"{name}_{part}_files.txt").write_text("\n".join(man["img_relpath"]) + "\n")

    s4 = [*exp, *split, "train.epochs=2", "train.batch_size=10", "train.device=cpu", "train.early_stop.min_epochs=1"]
    targets = {"final": [], "l10": ["features.name=clip_vitl14_l10", "features.dim=1024", "model.proj_dim=1024"],
               "l14": ["features.name=clip_vitl14_l14", "features.dim=1024", "model.proj_dim=1024"]}
    for key, extra in targets.items():
        tag = f"b2t_v2_{key}"
        for route in (("contrastive", "mse") if key == "final" else ("contrastive",)):
            _run([py, "scripts/stage4_train_align.py", "--config", "configs/b2t/align.yaml", "--set", *s4, *extra,
                  f"experiment.tag={tag}", f"loss.route={route}", f"experiment.name={route}_{key}"], env)
        _run([py, "scripts/stage4_select.py", "--config", "configs/b2t/align.yaml", "--tag", tag], env)
    vset = [*exp, *split]
    _run([py, "scripts/b2t.py", "vectors", "--name", "nice_final", "--selected", "b2t_v2_final", "--set", *vset], env)
    _run([py, "scripts/b2t.py", "vectors", "--name", "nice_final_mse", "--selected", "b2t_v2_final", "--route", "mse", "--set", *vset], env)
    _run([py, "scripts/b2t.py", "select-layer", "--set", *vset], env)
    sel = json.loads((tmp / "results/b2t/sub-01/alignment/layer_selection.json").read_text())
    assert sel["mid"] in ("l10", "l14") and sel["test_split_used"] is False

    _run([py, "scripts/stage3_make_captions.py", "--template", "--set", *exp, "captions.name=smoke"], env)
    caps = pd.read_csv(tmp / "data/captions/smoke_train.csv")["caption"].tolist()
    from .caption_utils import clean_concept
    from .protocol import load_protocol
    from .tiny_llm import build_tiny_llm
    P = load_protocol()
    words = [clean_concept(c) for c in pd.read_csv(tmp / "data/processed/sub-01/manifest_train.csv")["concept_name"]]
    llm, tok = build_tiny_llm(caps + words + [P["generation"]["prompt"]["instruction"], P["generation"]["prompt"]["system"]])
    llm.save_pretrained(str(tmp / "tiny_llm"))
    tok.save_pretrained(str(tmp / "tiny_llm"))

    cset = [*exp, *split, "captions.name=smoke", f"b2t.llm.name={tmp / 'tiny_llm'}", "b2t.llm.dtype=float32", "b2t.llm.device=cpu",
            "b2t.train.epochs=2", "b2t.train.batch_size=10", "b2t.train.eval_every_steps=5", "b2t.train.warmup_steps=2",
            "b2t.eval.batch_size=10", "b2t.generate.max_new_tokens=6", "b2t.generate.batch_size=4", "b2t.generate.check_no_cache=4"]
    core = ["img_final_label", "all_final", "all_final_nostage2", "img_final", "eeg_final", "eeg_final_nostage2"]
    order = {"k1": core + ["img_final_label_t2tloss", "all_final_t2tloss"],
             "k16": core + ["img_mid", "eeg_mid", "all_final_labelmid", "frozen_direct", "frozen_recenter", "img_final_noise",
                            "frozen_noise_direct", "frozen_noise_recenter"]}
    paper = {"ALL", "ONLY_OBJ", "ONLY_EEG", "OBJ+RAND_EMB"}
    for group, exps in order.items():
        g = P["groups"][group]
        root = tmp / "results/b2t/sub-01" / g["tag"]
        for e in exps:
            _run([py, "scripts/b2t.py", "caption", "--group", group, "--config", f"configs/b2t/{e}.yaml", "--set", *cset], env)
            sm, gen = json.loads((root / e / "summary.json").read_text()), json.loads((root / e / "generation.json").read_text())
            cap = pd.read_csv(root / e / "test_captions.csv", keep_default_na=False)
            assert sm["n_soft_tokens"] == g["n_soft_tokens"] and sm["tag"] == g["tag"], f"{group}/{e}: wrong group settings"
            assert not any("test" in a for a in sm["inputs"]["arrays_read"]), f"{e}: training read test arrays {sm['inputs']['arrays_read']}"
            assert "reference" not in cap.columns and gen["test_references_read"] is False
            assert set(cap.groupby("system").size()) == {N_TE}, cap.groupby("system").size()
            gt = cap[cap["label_source"] == "ground_truth"]
            assert set(gt["system"]) <= {"ref:oracle_label"} and (gt["uses_ground_truth"] == 1).all(), f"{e}: true label outside the reference system"
            assert (root / e / "test_ref_nll.csv").exists() and (root / e / "val_captions.csv").exists()
            if sm["use_label"] and gen["inputs"]["input"] == "eeg":
                assert paper <= set(cap["system"]) and set(cap.loc[cap["paper_ablation"] == 1, "system"]) == paper, f"{e}: paper ablations missing"
                assert sm["labels"]["train_filter"] == "none" and 0.0 <= sm["labels"]["train_label_accuracy"] <= 1.0
            else:
                assert not (paper & set(cap["system"])), f"{group}/{e}: a system without label training must not carry a paper-ablation name"
            print(f"[smoke] {group}/{e}: systems {sorted(cap['system'].unique())}")
        allc = pd.read_csv(root / "all_final/test_captions.csv", keep_default_na=False)
        assert paper | {"ALL:shuffled_vec_fixed_label", "ALL:shuffled_joint", "ALL:constant_mean_fixed_label", "ref:oracle_label",
                        "ref:image_feature"} == set(allc["system"])
        by = lambda s_: allc[allc["system"] == s_].sort_values("sample_id")                          # noqa: E731
        assert by("ALL:shuffled_vec_fixed_label")["label_pred"].tolist() == by("ALL")["label_pred"].tolist(), "fixed-label control changed a label"
        assert set(by("ONLY_OBJ")["soft_input"]) == {"none"} and set(by("ONLY_EEG")["label_source"]) == {"none"}
        assert set(by("OBJ+RAND_EMB")["soft_input"]) == {"random"} and set(by("ALL")["label_source"]) == {"eeg_retrieval"}
        genj = json.loads((root / "all_final/generation.json").read_text())
        assert genj["decoding"]["method"].startswith("greedy, key/value cache") and genj["decoding"]["cache_check"]["identical_captions"] == 4
        assert json.loads((root / "all_final_t2tloss/summary.json").read_text())["loss_scope"] == "prompt_and_caption" if group == "k1" else True
        # a finished experiment keeps its adapter; a second generation for the same tag is refused
        ck = tmp / "checkpoints/b2t/sub-01" / g["tag"] / "eeg_final/adapter_best.pt"
        before = ck.stat().st_mtime
        _run([py, "scripts/b2t.py", "caption", "--group", group, "--config", "configs/b2t/eeg_final.yaml", "--set", *cset], env, expect=3)
        assert ck.stat().st_mtime == before

        eset = [*cset, "b2t.evaluation.bertscore.enabled=false", "b2t.evaluation.n_boot=200", f"b2t.evaluation.judge.model_name={tmp / 'tiny_llm'}",
                "b2t.evaluation.judge.dtype=float32", "b2t.evaluation.judge.device=cpu", "b2t.evaluation.judge.batch_size=5",
                "b2t.evaluation.judge.max_new_tokens=4"]
        _run([py, "scripts/b2t.py", "eval", "--group", group, "--parts", "retrieval", "metrics", "judge", "report", "--set", *eset], env)
        per = pd.read_csv(root / "eval/per_caption.csv", keep_default_na=False, na_values=[""])
        top = per[per["system"] == "anchor:reference"]
        assert (top["rouge1"] > 0.99).all() and (top["obj_named"] == 1).all() and set(per["tag"]) == {g["tag"]}
        summ = json.loads((root / "eval/summary.json").read_text())
        from .protocol import comparisons_for
        assert len(summ["comparisons"]) == len(comparisons_for(P, group)), (group, sorted(summ["comparisons"]))
        assert "Split by whether the predicted label was right" in (root / "eval/tables.md").read_text()
        print(f"[smoke] {group}: {len(exps)} caption experiments, {len(summ['comparisons'])} paired comparisons")

    # weights are reused only for an identical training fingerprint: same experiment under another tag -> copied, not retrained
    _run([py, "scripts/b2t.py", "caption", "--group", "k1", "--any-tag", "--config", "configs/b2t/img_final.yaml", "--parts", "train",
          "--set", *cset, "b2t.tag=reuse_check"], env)
    r = json.loads((tmp / "results/b2t/sub-01/reuse_check/img_final/summary.json").read_text())
    assert r["reused_from"]["tag"] == "b2t_v2_k1" and r["train_fingerprint"] == json.loads(
        (tmp / "results/b2t/sub-01/b2t_v2_k1/img_final/summary.json").read_text())["train_fingerprint"]
    _run([py, "scripts/b2t.py", "caption", "--group", "k1", "--any-tag", "--config", "configs/b2t/img_final.yaml", "--parts", "train",
          "--set", *cset, "b2t.tag=reuse_check2", "b2t.train.lr=1.0e-4"], env)                       # another recipe -> trained, not copied
    assert "reused_from" not in json.loads((tmp / "results/b2t/sub-01/reuse_check2/img_final/summary.json").read_text())

    # explicit, verified reuse: accepted for an identical run, refused (not silently retrained) across token counts
    _run([py, "scripts/b2t.py", "caption", "--group", "k1", "--any-tag", "--config", "configs/b2t/img_final.yaml", "--parts", "train",
          "--set", *cset, "b2t.tag=reuse_check3", "b2t.adapter.reuse_from=b2t_v2_k1/img_final"], env)
    r3 = json.loads((tmp / "results/b2t/sub-01/reuse_check3/img_final/summary.json").read_text())
    assert r3["reused_from"]["explicit"] is True and "n_soft_tokens" in r3["reused_from"]["verified_fields"]
    _run([py, "scripts/b2t.py", "caption", "--group", "k1", "--any-tag", "--config", "configs/b2t/img_final.yaml", "--parts", "train",
          "--set", *cset, "b2t.tag=reuse_check4", "b2t.adapter.reuse_from=b2t_v2_k16/img_final"], env, expect=1)
    assert not (tmp / "checkpoints/b2t/sub-01/reuse_check4/img_final/adapter_best.pt").exists()
    # inside the two official tags every adapter was trained (or is a declared frozen copy); nothing crossed between k1 and k16
    for g in P["groups"].values():
        for f in (tmp / "results/b2t/sub-01" / g["tag"]).glob("*/summary.json"):
            if f.parent.name == "eval":
                continue
            sm = json.loads(f.read_text())
            assert "reused_from" not in sm and sm["n_soft_tokens"] == g["n_soft_tokens"], f

    _run([py, "scripts/b2t.py", "decode-check", "--group", "k1", "--config", "configs/b2t/all_final.yaml", "--n", "6", "--set", *cset], env)
    dc = json.loads((tmp / "results/b2t/sub-01/b2t_v2_k1/all_final/decode_check_float32.json").read_text())
    assert dc["identical_captions"] == dc["n"] == 6 and dc["cached_batch_vs_single_rows"]["identical_captions"] == 6 and dc["explicit_positions"]
    _run([py, "scripts/b2t.py", "trace", "--group", "k1", "--experiment", "all_final", "--sample-id", "0", "--set", *cset], env)
    _run([py, "scripts/b2t.py", "manifest", "--results-root", str(tmp / "results")], env)
    print("\n[smoke] protocol b2t_v2 end to end: OK (both groups)")
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0
