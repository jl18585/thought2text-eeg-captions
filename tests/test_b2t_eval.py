"""Unified protocol, M4/M6 and the protocol file: index alignment, concept isolation, training-only statistics,
metric scaling, paired comparisons."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l import unified_eval as U  # noqa: E402
from b2l.protocol import (assert_in_group, check_protocol, comparisons_for, experiment_entry, experiment_status, group_overrides,  # noqa: E402
                          load_protocol, manifest_markdown, systems_of)


# ----------------------------------------------------------------------------------------------- protocol
def test_protocol_matches_the_repository():
    """Hashes, split, concept isolation, caption order and every fixed setting of configs/b2t/."""
    res = check_protocol(load_protocol())
    failed = [m for s, m in res if s == "FAIL"]
    assert not failed, failed
    assert len(res) > 100


def test_protocol_check_notices_a_changed_setting(monkeypatch, tmp_path):
    P = load_protocol()
    P["generation"]["decoding"]["max_new_tokens"] = 99
    P["data"]["split"]["val_hash"] = "0" * 16
    failed = [m for s, m in check_protocol(P) if s == "FAIL"]
    assert any("max_new_tokens" in m for m in failed) and any("split.val_hash" in m for m in failed)


def test_manifest_lists_experiments_without_results_as_not_run(tmp_path):
    P = load_protocol()
    rows = experiment_status(P, tmp_path)                                  # empty results folder
    assert rows and all(r["status"] == "not run" and not r["evaluated"] for r in rows)
    d = tmp_path / "b2t" / "sub-01" / "b2t_v2_k1" / "eeg_final"
    d.mkdir(parents=True)
    (d / "summary.json").write_text("{}")
    st = {(r["group"], r["id"]): r["status"] for r in experiment_status(P, tmp_path)}
    assert st[("k1", "eeg_final")].startswith("adapter ready") and st[("k1", "img_final")] == "not run"
    assert st[("k16", "eeg_final")] == "not run"                           # a k1 result says nothing about k16
    md = manifest_markdown(P, experiment_status(P, tmp_path))
    assert "**not run**" in md and "paper_method_comparison" in md and "independent_nolabel_baseline" in md
    assert "engineering_extension" in md and "improvement_A" in md and "improvement_B" in md
    assert "## A. k = 1 label-assisted main baseline" in md and "## B. independent no-label" in md and "## C. k = 16" in md
    assert "## Deferred" in md and "**not run — deferred**" in md
    # results stored under the superseded tags do not count for this protocol
    old = tmp_path / "b2t" / "sub-01" / "b2t_v1" / "all_final"
    old.mkdir(parents=True)
    (old / "generation.json").write_text("{}")
    assert {(r["group"], r["id"]): r["status"] for r in experiment_status(P, tmp_path)}[("k1", "all_final")] == "not run"


def test_groups_fix_only_tag_and_token_count_and_each_experiment_belongs_to_declared_groups():
    P = load_protocol()
    assert group_overrides(P, "k1") == ["b2t.tag=b2t_v2_k1", "b2t.adapter.n_soft_tokens=1"]
    assert group_overrides(P, "k16") == ["b2t.tag=b2t_v2_k16", "b2t.adapter.n_soft_tokens=16"]
    with pytest.raises(KeyError):
        group_overrides(P, "k4")
    assert_in_group(P, "all_final", "k1")
    assert_in_group(P, "eeg_mid", "k16")
    with pytest.raises(ValueError):                                         # improvements are defined on the k16 baseline only
        assert_in_group(P, "eeg_mid", "k1")
    with pytest.raises(ValueError):
        assert_in_group(P, "all_final_t2tloss", "k16")
    names = lambda g: {c["name"] for c in comparisons_for(P, g)}            # noqa: E731
    assert any("Improvement A" in n for n in names("k16")) and not any("Improvement" in n for n in names("k1"))
    assert any("loss scope" in n for n in names("k1")) and not any("loss scope" in n for n in names("k16"))
    # no comparison mixes the groups: both sides of a comparison are always read from one tag
    for g in P["groups"]:
        for c in comparisons_for(P, g):
            assert all(g in experiment_entry(P, c[s]["experiment"])["groups"] for s in ("a", "b"))


def test_paper_ablations_are_inference_settings_and_the_no_label_system_keeps_its_own_name():
    from b2l.config import load_config
    P = load_protocol()
    for g in ("k1", "k16"):
        cfg = load_config("configs/b2t/all_final.yaml", group_overrides(P, g))
        assert {"ALL", "ONLY_OBJ", "ONLY_EEG", "OBJ+RAND_EMB"} <= set(systems_of(cfg))
        assert cfg["b2t"]["labels"]["enabled"] and cfg["b2t"]["adapter"]["init_from"] == "img_final_label"
        plain = systems_of(load_config("configs/b2t/eeg_final.yaml", group_overrides(P, g)))
        assert "ONLY_EEG" not in plain and "eeg:real" in plain
    assert set(P["paper_ablations"]["settings"]) == {"ALL", "ONLY_OBJ", "ONLY_EEG", "OBJ+RAND_EMB"}
    assert not [e for e in P["experiments"] if e["id"].lower() in ("only_eeg", "only_obj", "obj_rand_emb")]   # never experiments of their own
    olds = " ".join(m["old"] + " " + m["now"] for m in P["naming_map"])
    assert "B4_t2t_only_eeg_k1" in olds and "B5_t2t_only_eeg_k16" in olds and olds.count("not the paper's ONLY_EEG") >= 3
    assert P["version_relation"]["ported_from_feat_repro_system"]["numbering_map"]["B6_t2t_all_k1"] == "k1 all_final"


def test_result_tables_put_every_caption_set_in_exactly_one_section():
    mk = lambda exp, system, flag: pd.DataFrame({"protocol": "b2t_v2", "tag": "b2t_v2_k1", "experiment": exp, "system": system,       # noqa: E731
                                                 "sample_id": [0, 1], "candidate": ["a cat", "a dog"], "rouge1": [0.1, 0.2],
                                                 "paper_ablation": flag})
    per = pd.concat([mk("all_final", "ALL", 1), mk("all_final", "ONLY_EEG", 1), mk("all_final", "ALL:shuffled_joint", 0),
                     mk("eeg_final", "eeg:real", 0), mk("all_final", "ref:oracle_label", 0), mk("anchor", "anchor:reference", 0)])
    md = U.sectioned_markdown(per)
    parts = md.split("## ")[1:]
    assert [p.split("\n")[0][:14] for p in parts] == ["Paper settings", "Controls of th", "Systems traine", "References — n"]
    assert "| ONLY_EEG |" in parts[0] and "eeg:real" not in parts[0]         # the inference ablation and the no-label system never share a table
    assert "eeg:real" in parts[2] and "ONLY_EEG" not in parts[2].split("\n", 1)[1]
    assert "ref:oracle_label (reference, not EEG)" in parts[3] and "oracle" not in parts[0]
    assert U.section_of("ONLY_EEG", 1) == "paper" and U.section_of("eeg:real", 0) == "nolabel"


# ----------------------------------------------------------------------------------------------- metrics
def test_obj_named_strict_and_alias():
    assert U.obj_named("Two aircraft carriers at sea.", "aircraft_carrier") == (True, True)
    assert U.obj_named("A warship at sea.", "aircraft_carrier") == (False, False)                  # synonym not listed
    assert U.obj_named("A warship at sea.", "aircraft_carrier", {"aircraft_carrier": ["warship"]}) == (False, True)
    assert U.obj_named("An elegant chair.", "leg") == (False, False)                               # whole words only
    assert U.obj_named("A baseball bat.", "bat2") == (True, True)                                  # trailing digits are not part of the name


def test_clipscore_scaling_check_detects_double_scaling():
    cos = np.array([0.3, -0.1, 0.2])
    ok = pd.DataFrame({"clip_cos": cos, "clipscore": 2.5 * np.clip(cos, 0, None)})
    twice = pd.DataFrame({"clip_cos": cos, "clipscore": 6.25 * np.clip(cos, 0, None)})
    assert U.check_clipscore_scaling(ok)["scaled_once"] is True
    r = U.check_clipscore_scaling(twice)
    assert r["scaled_once"] is False and r["looks_scaled_twice"] is True


def test_cap2img_ranks_use_the_own_picture_of_every_sample():
    img = np.eye(4)
    text = np.array([[0.9, 0.1, 0, 0], [0.8, 0.6, 0, 0], [0, 0, 1.0, 0]])
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    r = U.cap2img(text, img, own=np.array([0, 1, 3]), csls_k=2)
    assert r["cap2img_rank"].tolist() == [1, 2, 2] and r["cap2img_top1"].tolist() == [1.0, 0.0, 0.0]
    assert np.allclose(r["clip_cos"], [text[0, 0], text[1, 1], 0.0])
    assert np.allclose(r["cap2img_rr"], [1.0, 0.5, 0.5])


def test_diversity_is_about_variety_not_correctness():
    same = U.diversity(["a cat on a mat."] * 10)
    varied = U.diversity([f"a thing{i} on mat{i}." for i in range(10)])
    assert same["n_unique_captions"] == 1 and same["most_common_share"] == 1.0
    assert varied["n_unique_captions"] == 10 and varied["distinct2"] > same["distinct2"]


# ----------------------------------------------------------------------------------------------- pairing
def _frame(protocol="p", experiment="e", system="s", vals=None, ids=None, refs=None):
    ids = list(range(len(vals))) if ids is None else ids
    return pd.DataFrame({"protocol": protocol, "tag": "t", "experiment": experiment, "system": system, "sample_id": ids,
                         "concept": [f"c{i // 2}" for i in ids], "reference": refs or [f"r{i}" for i in ids],
                         "candidate_raw": "x", "candidate": "x", "m": vals})


def test_pairs_are_aligned_by_sample_id_not_by_row_order():
    a = _frame(system="a", vals=[1.0, 2.0, 3.0, 4.0])
    b = _frame(system="b", vals=[40.0, 30.0, 20.0, 10.0], ids=[3, 2, 1, 0])        # stored in another order
    va, vb, ids, _ = U.aligned_pair(pd.concat([a, b]), {"system": "a"}, {"system": "b"}, "m")
    assert ids.tolist() == [0, 1, 2, 3] and va.tolist() == [1, 2, 3, 4] and vb.tolist() == [10, 20, 30, 40]


def test_comparisons_across_protocols_sample_sets_or_references_are_refused():
    a = _frame(system="a", vals=[1.0, 2.0])
    with pytest.raises(ValueError, match="across protocols"):
        U.aligned_pair(pd.concat([a, _frame(protocol="q", system="b", vals=[1.0, 2.0])]), {"system": "a"}, {"system": "b"}, "m")
    with pytest.raises(ValueError, match="same sample ids"):
        U.aligned_pair(pd.concat([a, _frame(system="b", vals=[1.0, 2.0], ids=[0, 5])]), {"system": "a"}, {"system": "b"}, "m")
    with pytest.raises(ValueError, match="different reference"):
        U.aligned_pair(pd.concat([a, _frame(system="b", vals=[1.0, 2.0], refs=["other", "refs"])]), {"system": "a"}, {"system": "b"}, "m")
    with pytest.raises(ValueError, match="more than one experiment"):
        U.aligned_pair(pd.concat([a, _frame(experiment="e2", system="a", vals=[1.0, 2.0]), _frame(system="b", vals=[1.0, 2.0])]),
                       {"system": "a"}, {"system": "b"}, "m")


def test_paired_bootstrap_uses_the_pairing_and_cluster_resampling_respects_concepts():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 5, 400)                                           # large shared per-sample variation
    a, b = base + 0.3 + rng.normal(0, 0.1, 400), base + rng.normal(0, 0.1, 400)
    r = U.paired_bootstrap(a, b, n_boot=2000, seed=1)
    assert r["ci_excludes_zero"] and abs(r["diff"] - 0.3) < 0.05 and r["unit"] == "sample" and r["n"] == 400
    # 40 concepts x 10 pictures with a concept-level effect: resampling pictures understates the uncertainty
    concept = np.repeat(np.arange(40), 10)
    d = np.repeat(rng.normal(0.0, 1.0, 40), 10) + rng.normal(0, 0.05, 400)
    by_sample = U.paired_bootstrap(d, np.zeros(400), n_boot=2000, seed=1)
    by_concept = U.paired_bootstrap(d, np.zeros(400), n_boot=2000, seed=1, clusters=concept)
    w = lambda r: r["ci95"][1] - r["ci95"][0]                               # noqa: E731
    assert by_concept["unit"] == "cluster" and by_concept["n_units"] == 40 and w(by_concept) > 2.0 * w(by_sample)
    # one picture per concept (the test split): both units coincide
    one = U.paired_bootstrap(a[:40], b[:40], n_boot=500, seed=2, clusters=np.arange(40))
    assert one["n_units"] == 40 and one["n"] == 40
    nan = U.paired_bootstrap([np.nan, 1.0, 2.0], [0.0, np.nan, 1.0], n_boot=100)
    assert nan["n"] == 1 and nan["diff"] == 1.0


def test_tables_keep_protocols_apart_and_mark_reference_systems():
    df = pd.concat([_frame(protocol="p1", system="eeg:real", vals=[0.1, 0.2]).rename(columns={"m": "rouge1"}),
                    _frame(protocol="p1", system="ref:image_feature", vals=[0.5, 0.6]).rename(columns={"m": "rouge1"}),
                    _frame(protocol="p2", system="eeg:real", vals=[0.3, 0.4]).rename(columns={"m": "rouge1"})])
    md = U.tables_markdown(U.summarise(df))
    assert md.count("### Protocol") == 2 and "ref:image_feature (reference, not EEG)" in md
    assert "| 15.0 |" in md and "| 35.0 |" in md                            # ROUGE shown x100, one block each


def test_legacy_files_keep_their_protocol_id(tmp_path):
    f = tmp_path / "per_caption.csv"
    pd.DataFrame({"system": ["contrastive:real", "anchor:reference"], "route": ["contrastive", "anchor"], "cond_idx": [0, 0],
                  "concept": ["bat2", "bat2"], "reference": ["A bat.", "A bat."], "candidate_raw": ["A dog.", "A bat."],
                  "candidate": ["A dog.", "A bat."], "object_hit": [0, 1], "rouge1": [0.5, 1.0], "clip_cos": [0.1, 0.3],
                  "clipscore": [0.25, 0.75]}).to_csv(f, index=False)
    d = U.adapt_legacy(f, "main_v1", "v1")
    assert set(d["protocol"]) == {"main_v1"} and d["obj_named"].tolist() == [0.0, 1.0] and d["sample_id"].tolist() == [0, 0]
    assert U.check_clipscore_scaling(d)["scaled_once"]


# ----------------------------------------------------------------------------------------------- vectors
def test_geometry_separates_ranking_from_position_and_collapse():
    torch = pytest.importorskip("torch")
    from b2l.vectors import geometry_report
    torch.manual_seed(0)
    y = torch.nn.functional.normalize(torch.randn(60, 32) + 2.0, dim=-1)           # pictures share a strong mean direction
    perfect = geometry_report(y, y)
    assert perfect["top1"] == 1.0 and perfect["cos_true"] == pytest.approx(1.0, abs=1e-5)
    centred = torch.nn.functional.normalize(y - y.mean(0, keepdim=True), dim=-1)   # ranks well, sits elsewhere
    g = geometry_report(centred, y)
    assert g["top1"] > 0.9 and g["cos_true"] < 0.6 and g["cos_to_img_mean"] < 0.1
    mean = torch.nn.functional.normalize(y.mean(0, keepdim=True), dim=-1).expand(60, -1)            # collapsed predictor
    c = geometry_report(mean, y)
    assert c["cos_true"] > g["cos_true"] and c["pair_cos_eeg"] > 0.99 and c["top5"] <= 5 / 60 + 1e-6
    assert c["cos_true"] == pytest.approx(c["mean_predictor_cos_true"], abs=1e-5)


def test_recentering_statistics_and_adapter_training_never_read_test_rows(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from b2l import b2t_run
    from b2l.vectors import cache_dir
    cfg = {"experiment": {"output_root": str(tmp_path)}, "subject": "s", "split": {"split_file": str(tmp_path / "split.json")},
           "b2t": {"vectors": {"cache": "c", "input": "eeg", "transform": "recenter"}}}
    (tmp_path / "split.json").write_text(json.dumps({"train_hash": "a", "val_hash": "b"}))
    d = cache_dir(cfg, "c")
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    unit = lambda a: (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)                # noqa: E731
    arrays = {f"{k}_{s}": unit(rng.normal(size=(n, 6)) + (3 if k == "z" else -3)) for k in ("z", "img") for s, n in
              (("train", 30), ("val", 8), ("test", 5))}
    arrays["z_test"] = unit(rng.normal(size=(5, 6)) + 50)                                              # very different test rows
    for s, n in (("train", 30), ("val", 8), ("test", 5)):
        arrays[f"cond_{s}"], arrays[f"concept_{s}"] = np.arange(n), np.array([f"c{i}" for i in range(n)])
    np.savez(d / "vectors.npz", **arrays)
    (d / "meta.json").write_text(json.dumps({"split": {"train_hash": "a", "val_hash": "b"}, "features": "f", "dim": 6,
                                             "encoder_checkpoint_sha256": "x", "vectors_sha256": "y"}))
    inp = b2t_run.Inputs(cfg, torch.device("cpu"))
    z_tr, z_va = inp.z("train"), inp.z("val")
    assert not any("test" in k for k in inp.cache.loaded), inp.cache.loaded                           # training path
    want = torch.nn.functional.normalize(torch.from_numpy(arrays["z_val"] - arrays["z_train"].mean(0) + arrays["img_train"].mean(0)), dim=-1)
    assert torch.allclose(z_va, want, atol=1e-5)                                                      # means from the training rows only
    assert torch.allclose(z_tr.norm(dim=-1), torch.ones(30), atol=1e-5)
    (d / "meta.json").write_text(json.dumps({"split": {"train_hash": "OTHER", "val_hash": "b"}, "features": "f", "dim": 6,
                                             "encoder_checkpoint_sha256": "x", "vectors_sha256": "y"}))
    with pytest.raises(ValueError, match="another split"):                                            # cache of another split is refused
        b2t_run.Inputs(cfg, torch.device("cpu"))


def test_clip_table_follows_the_row_order_of_the_caption_table():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(4, 8))
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    feats = {f"cap{i}": img[i] for i in range(4)}                          # caption i matches picture i exactly
    feats["other"] = -img[0]
    base = pd.DataFrame({"uid": ["a", "b", "a", "b", "a", "b", "a", "b"],  # two caption sets, rows interleaved
                         "sample_id": [3, 0, 2, 1, 1, 2, 0, 3],
                         "candidate_raw": ["cap3", "other", "cap2", "cap1", "cap1", "cap2", "cap0", "cap3"]})
    t = U.clip_table(base, feats, img, {i: i for i in range(4)})
    assert t[["system", "cond_idx"]].values.tolist() == base[["uid", "sample_id"]].values.tolist()
    assert t.loc[t["system"] == "a", "cap2img_top1"].tolist() == [1.0] * 4 and np.allclose(t.loc[t["system"] == "a", "clip_cos"], 1.0)
    assert t.loc[1, "clip_cos"] == pytest.approx(-1.0) and t.loc[1, "clipscore"] == 0.0 and t.loc[1, "cap2img_rank"] == 4
    assert U.check_clipscore_scaling(t)["scaled_once"]


# ----------------------------------------------------------------------------------------------- weight reuse
def test_adapter_reuse_is_verified_field_by_field(tmp_path):
    """Ported from feat/repro-system (verified reuse), with the wider field list of this protocol: a checkpoint is
    copied only if data, split, initial checkpoint, prompt, loss scope, token count and the whole recipe agree."""
    import copy
    import hashlib

    from b2l.b2t_run import find_compatible_adapter, fingerprint_mismatches

    want = {"subject": "sub-01", "vectors_sha256": "v1", "encoder_checkpoint_sha256": "e1", "features": {"name": "clip_vitl14", "dim": 768},
            "input": "image", "transform": "none", "split": {"mode": "concept", "train_hash": "a", "val_hash": "b"},
            "captions": {"name": "c", "sha256": "s"}, "init_sha256": None, "prompt": {"system": "You are a helpful assistant.", "instruction": "i"},
            "labels": {"in_prompt": True, "method": "raw", "train_filter": "none", "label_cache_sha256": None}, "loss_scope": "caption",
            "n_soft_tokens": 1, "train_enabled": True, "llm": {"name": "q", "dtype": "bfloat16"}, "train": {"lr": 2e-4, "epochs": 5}, "seed": 2023}
    assert fingerprint_mismatches(want, copy.deepcopy(want)) == []
    assert fingerprint_mismatches(want, None) == ["the source has no recorded training fingerprint"]
    changes = {"n_soft_tokens": 16, "loss_scope": "prompt_and_caption", "init_sha256": "x", "vectors_sha256": "v2", "seed": 1,
               "split": {**want["split"], "val_hash": "z"}, "prompt": {**want["prompt"], "system": None},
               "train": {**want["train"], "lr": 1e-4}, "captions": {"name": "c", "sha256": "other"},
               "labels": {**want["labels"], "in_prompt": False}, "llm": {"name": "q", "dtype": "float32"}}
    for field, value in changes.items():
        got = {**copy.deepcopy(want), field: value}
        diff = fingerprint_mismatches(want, got)
        assert len(diff) == 1 and diff[0].startswith(field), (field, diff)   # each of them alone blocks reuse and is named

    # on-disk behaviour: the k = 16 adapter is never offered to a k = 1 run; an identical run is; a changed file is refused
    cfg = {"subject": "sub-01", "experiment": {"output_root": str(tmp_path)}, "b2t": {"adapter": {"reuse_compatible": True}}}
    root = tmp_path / "results" / "b2t" / "sub-01"

    def run(tag, parts, payload=b"weights"):
        d = root / tag / "img_final_label"
        d.mkdir(parents=True)
        ck = d / "adapter_best.pt"
        ck.write_bytes(payload)
        (d / "summary.json").write_text(json.dumps({"train_fingerprint_parts": parts, "stop_reason": "early_stop", "checkpoint_best": str(ck),
                                                    "adapter_sha256": hashlib.sha256(payload).hexdigest()}))
        return ck

    run("b2t_v2_k16", {**want, "n_soft_tokens": 16})
    own = root / "new_tag" / "img_final_label"
    assert find_compatible_adapter(cfg, want, own) is None                  # only a 16-token adapter exists
    ck = run("b2t_v2_k1", want)
    assert find_compatible_adapter(cfg, want, own)[0] == ck
    explicit = {**cfg, "b2t": {"adapter": {"reuse_from": "b2t_v2_k16/img_final_label"}}}
    with pytest.raises(ValueError, match="n_soft_tokens: source=16 != target=1"):
        find_compatible_adapter(explicit, want, own)
    with pytest.raises(FileNotFoundError):
        find_compatible_adapter({**cfg, "b2t": {"adapter": {"reuse_from": "nowhere/img_final_label"}}}, want, own)
    ck.write_bytes(b"changed after the run")
    assert find_compatible_adapter(cfg, want, own) is None
    with pytest.raises(ValueError, match="recorded sha256"):
        find_compatible_adapter({**cfg, "b2t": {"adapter": {"reuse_from": "b2t_v2_k1/img_final_label"}}}, want, own)
