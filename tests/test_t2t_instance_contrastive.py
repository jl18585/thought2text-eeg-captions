"""Regression checks for the picture-level contrastive Stage-1 term, its calibration and the retrieval metrics."""
import copy
import importlib.util
import math
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from b2l.t2t.channelnet import ChannelNetEncoder
from b2l.t2t.dataset import CVPR2017TrialDataset, load_raw_cvpr2017, load_split_indices
from b2l.t2t.instance_contrastive import (ContrastiveTerm, ImageBank, bootstrap_means, calibrate_weights,
                                          cosine_matrix, derange_within_groups, embed_split, image_means, info_nce,
                                          retrieval_per_trial)
from b2l.t2t.resume import rng_state, state_dict_sha
from b2l.t2t.train_stage1 import run_t2t_stage1

spec = importlib.util.spec_from_file_location("t2t_smoke", ROOT / "scripts/t2t_smoke_test.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)

TAU = 0.07


def toy_bank(seed=0, dim=8):
    """7 pictures in 3 classes; trial list is unsorted and repeats pictures (two subjects, repeated trials)."""
    g = torch.Generator().manual_seed(seed)
    clip = torch.randn(40, dim, generator=g) * 3          # indexed by picture id, like the CLIP cache
    label_of = {30: 2, 5: 0, 12: 1, 9: 0, 21: 1, 17: 1, 33: 2}
    trials = [30, 5, 12, 9, 5, 21, 17, 33, 12, 12, 30]
    bank = ImageBank.from_trials(trials, [label_of[i] for i in trials], clip)
    return bank, clip, label_of


def manual_loss(z, clip, label_of, image_id, mode):
    zn = F.normalize(z, dim=-1)
    cands = sorted(label_of) if mode == "global" else sorted(i for i in label_of if label_of[i] == label_of[image_id])
    logits = torch.stack([(zn * F.normalize(clip[j], dim=-1)).sum() / TAU for j in cands])
    return F.cross_entropy(logits[None], torch.tensor([cands.index(image_id)]))


def test_bank_is_deduplicated_and_positive_rows_are_exact():
    bank, clip, label_of = toy_bank()
    assert bank.image_ids == [5, 9, 12, 17, 21, 30, 33] and len(bank) == 7
    assert bank.labels.tolist() == [label_of[i] for i in bank.image_ids]
    assert bank.rows([12, 30, 12, 5]).tolist() == [2, 5, 2, 0]
    torch.testing.assert_close(bank.raw, clip[bank.image_ids])
    torch.testing.assert_close(bank.unit.norm(dim=-1), torch.ones(7))
    with pytest.raises(KeyError):
        bank.rows([4])                                    # a picture outside the bank can never be a positive
    with pytest.raises(ValueError):
        ImageBank([5, 5], [0, 0], clip[[5, 5]])           # one row per picture id
    with pytest.raises(ValueError):
        ImageBank.from_trials([5, 5], [0, 1], clip)       # a picture with two classes


@pytest.mark.parametrize("mode", ["global", "same_class"])
def test_loss_matches_the_formula_per_trial(mode):
    bank, clip, label_of = toy_bank()
    ids = [12, 30, 5, 12, 33, 17]
    z = torch.randn(len(ids), 8, generator=torch.Generator().manual_seed(1)) * 5
    got = info_nce(z, bank, ids, mode, TAU, reduction="none")
    want = torch.stack([manual_loss(z[k], clip, label_of, i, mode) for k, i in enumerate(ids)])
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(info_nce(z, bank, ids, mode, TAU), want.mean(), atol=1e-5, rtol=1e-5)
    # z equal to its own picture vector is the best candidate of every set
    own = info_nce(clip[ids], bank, ids, mode, TAU, reduction="none")
    assert (own < math.log(len(bank))).all() and (own < got).all()


def test_same_class_denominator_holds_only_the_class_and_the_positive():
    bank, clip, label_of = toy_bank()
    ids = [12, 5, 30]
    z = torch.randn(3, 8, generator=torch.Generator().manual_seed(2))
    base = info_nce(z, bank, ids, "same_class", TAU, reduction="none")
    other = copy.deepcopy(clip)
    for i in (5, 9, 30, 33):                              # pictures outside class 1
        other[i] = torch.randn(8)
    moved = info_nce(z, ImageBank.from_trials(sorted(label_of), [label_of[i] for i in sorted(label_of)], other),
                     ids, "same_class", TAU, reduction="none")
    torch.testing.assert_close(moved[0], base[0])         # the class-1 trial does not see them
    assert not torch.isclose(moved[1], base[1]) and not torch.isclose(moved[2], base[2])
    other = copy.deepcopy(clip)
    other[21] = torch.randn(8)                            # a classmate of picture 12
    moved = info_nce(z, ImageBank.from_trials(sorted(label_of), [label_of[i] for i in sorted(label_of)], other),
                     ids, "same_class", TAU, reduction="none")
    assert not torch.isclose(moved[0], base[0])
    torch.testing.assert_close(moved[1:], base[1:])
    # a class with a single picture has only its positive in the denominator
    single = ImageBank([1, 2, 3], [0, 0, 1], clip[[1, 2, 3]])
    torch.testing.assert_close(info_nce(z[:1], single, [3], "same_class", TAU), torch.zeros(()), atol=1e-6, rtol=0)
    assert (base >= 0).all()


def test_repeated_pictures_share_one_positive_and_are_never_negatives():
    bank, clip, label_of = toy_bank()
    z = torch.randn(1, 8, generator=torch.Generator().manual_seed(3)).repeat(3, 1)
    for mode in ("global", "same_class"):
        twice = info_nce(z, bank, [12, 12, 12], mode, TAU, reduction="none")
        torch.testing.assert_close(twice, twice[:1].expand(3))
        # the batch composition does not matter: candidates come from the bank, not from the batch
        alone = info_nce(z[:1], bank, [12], mode, TAU, reduction="none")
        mixed = info_nce(torch.cat([z[:1], torch.randn(4, 8)]), bank, [12, 12, 5, 30, 17], mode, TAU, reduction="none")
        torch.testing.assert_close(alone, mixed[:1])
        torch.testing.assert_close(alone[0], manual_loss(z[0], clip, label_of, 12, mode), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["global", "same_class"])
@pytest.mark.parametrize("chunk", [1, 2, 3, 6, 50])
def test_chunked_bank_gives_the_same_loss_and_gradient(mode, chunk):
    bank, _, _ = toy_bank()
    ids = [12, 30, 5, 12, 33, 17, 9]
    z0 = torch.randn(len(ids), 8, generator=torch.Generator().manual_seed(4))

    def run(c):
        z = z0.clone().requires_grad_(True)
        loss = info_nce(z, bank, ids, mode, TAU, chunk=c)
        return loss, torch.autograd.grad(loss, z)[0]

    full, g_full = run(0)
    part, g_part = run(chunk)
    torch.testing.assert_close(part, full, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_part, g_full, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(g_part).all() and g_part.norm() > 0


def test_zero_weight_and_mode_none_leave_the_original_loss_and_gradient():
    bank, clip, _ = toy_bank()
    ids = [12, 30, 5, 12]
    torch.manual_seed(5)
    lin = torch.nn.Linear(6, 8)
    head = torch.nn.Linear(8, 3)
    x, labels, v = torch.randn(4, 6), torch.tensor([1, 2, 0, 1]), clip[ids]

    def grads(term):
        lin.zero_grad(); head.zero_grad()
        z = lin(x)
        loss = 0.5 * F.mse_loss(z, v) + 0.5 * F.cross_entropy(head(z), labels)
        values = None
        if term is not None:
            added, values = term(z, ids)
            if added is not None:
                loss = loss + added
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in list(lin.parameters()) + list(head.parameters())], values

    base_loss, base_grads, _ = grads(None)
    for cfg in ({"mode": "none"}, {"mode": "global", "weight": 0.0}, {"mode": "same_class", "weight": 0.0}):
        loss, got, values = grads(ContrastiveTerm({**cfg, "temperature": TAU}, bank))
        assert torch.equal(loss, base_loss) and all(torch.equal(a, b) for a, b in zip(got, base_grads))
        assert set(values) == {"global", "same_class"} and all(math.isfinite(x) for x in values.values())
    loss, got, _ = grads(ContrastiveTerm({"mode": "same_class", "weight": 0.3, "temperature": TAU}, bank))
    assert loss > base_loss and not torch.equal(got[0], base_grads[0])
    assert torch.equal(got[2], base_grads[2])              # the classifier head is not touched by the new term


def test_frozen_picture_features_get_no_gradient_and_z_does():
    bank, _, _ = toy_bank()
    assert not bank.raw.requires_grad and not bank.unit.requires_grad
    z = torch.randn(3, 8, requires_grad=True)
    info_nce(z, bank, [12, 30, 5], "global", TAU).backward()
    assert bank.raw.grad is None and bank.unit.grad is None
    assert torch.isfinite(z.grad).all() and z.grad.norm() > 0
    # only the direction of z matters inside the term
    torch.testing.assert_close(info_nce(z.detach() * 7, bank, [12, 30, 5], "global", TAU),
                               info_nce(z.detach(), bank, [12, 30, 5], "global", TAU), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close((z.grad * z.detach()).sum(dim=-1), torch.zeros(3), atol=1e-5, rtol=0)


@pytest.mark.parametrize("mode", ["global", "same_class"])
def test_numerically_stable_for_large_vectors_and_small_temperature(mode):
    bank, clip, _ = toy_bank()
    z = (torch.randn(4, 8) * 1e6).requires_grad_(True)
    loss = info_nce(z, bank, [12, 30, 5, 9], mode, temperature=1e-3, chunk=2)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
    exact = info_nce(clip[[12, 30]] * 1e4, bank, [12, 30], mode, temperature=1e-3)
    assert torch.isfinite(exact) and exact < 1e-3
    with pytest.raises(ValueError):
        info_nce(z, bank, [12, 30, 5, 9], mode, temperature=0.0)


def tiny_model():
    torch.manual_seed(11)
    return ChannelNetEncoder.from_config(dict(in_channels=1, temp_channels=2, out_channels=4, num_classes=3,
        embedding_size=8, input_width=440, input_height=16, num_temp_layers=2, num_spatial_layers=2,
        num_residual_blocks=1))


def test_calibration_restores_weights_batchnorm_mode_and_random_streams():
    bank, clip, _ = toy_bank()
    model = tiny_model()
    ids = [12, 30, 5, 9, 21, 17, 33, 12]
    g = torch.Generator().manual_seed(0)
    batches = [{"eeg": torch.randn(4, 1, 16, 440, generator=g), "clip_embed": clip[ids[k:k + 4]],
                "image_id": torch.tensor(ids[k:k + 4])} for k in (0, 4)] * 4
    for training in (True, False):
        model.train(training)
        torch.manual_seed(123); random.seed(123); np.random.seed(123)
        before, rng = state_dict_sha(model.state_dict()), rng_state()
        bn_before = {k: v.clone() for k, v in model.state_dict().items() if "running" in k or "num_batches" in k}
        out = calibrate_weights(model, batches, bank, "cpu", mse_weight=0.5, temperature=TAU, target_ratio=0.2)
        after = rng_state()
        assert state_dict_sha(model.state_dict()) == before and model.training is training
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in bn_before.items()) and bn_before
        assert torch.equal(rng["torch"], after["torch"]) and rng["python"] == after["python"]
        assert all(np.array_equal(a, b) for a, b in zip(rng["numpy"], after["numpy"]) if isinstance(a, np.ndarray))
    assert out["n_batches"] == 8 and len(out["batches"]) == 8
    for mode in ("global", "same_class"):
        w = out["weights"][mode]
        assert w["lambda"] > 0 and abs(w["achieved_ratio_median"] - 0.2) < 1e-9
        ratios = [r[f"grad_{mode}"] / r["grad_mse_weighted"] for r in out["batches"]]
        assert abs(w["lambda"] * float(np.median(ratios)) - 0.2) < 1e-9
    # the weighted gradient really has that size on a calibration batch
    model.train()
    torch.manual_seed(123)
    z = model(batches[0]["eeg"])[0].detach().requires_grad_(True)
    g_mse = torch.autograd.grad(0.5 * F.mse_loss(z, batches[0]["clip_embed"]), z)[0].norm()
    g_con = torch.autograd.grad(info_nce(z, bank, batches[0]["image_id"], "global", TAU), z)[0].norm()
    assert float(g_con / g_mse) == pytest.approx(out["batches"][0]["ratio_global_unweighted"], rel=1e-4)


def test_retrieval_metrics_ranks_ties_and_class_sets():
    labels = np.array([0, 0, 0, 1, 1])
    sims = np.array([[0.9, 0.5, 0.1, 0.95, 0.0],      # target 0: second overall, first in its class
                     [0.2, 0.2, 0.2, 0.2, 0.2],       # target 1: everything tied
                     [0.3, 0.6, 0.1, 0.0, 0.7],       # target 2: last in class
                     [0.0, 0.0, 0.0, 0.4, 0.4]])      # target 4: tied with its only classmate
    out = retrieval_per_trial(sims, np.array([0, 1, 2, 4]), labels)
    np.testing.assert_allclose(out["global_rank"], [2, 3, 4, 1.5])
    np.testing.assert_allclose(out["global_top1"], [0, 0.2, 0, 0.5])
    np.testing.assert_allclose(out["global_top5"], [1, 1, 1, 1])
    np.testing.assert_allclose(out["class_n"], [3, 3, 3, 2])
    np.testing.assert_allclose(out["class_rank"], [1, 2, 3, 1.5])
    np.testing.assert_allclose(out["class_top1"], [1, 1 / 3, 0, 0.5])
    np.testing.assert_allclose(out["class_pairwise"], [1, 0.5, 0, 0.5])
    np.testing.assert_allclose(out["class_mrr"], [1, 0.5, 1 / 3, 1 / 1.5])
    np.testing.assert_allclose(out["class_cos_margin"], [0.9 - 0.3, 0, 0.1 - 0.45, 0], atol=1e-12)
    np.testing.assert_allclose(out["chance_class_top1"], [1 / 3, 1 / 3, 1 / 3, 0.5])
    np.testing.assert_allclose(out["chance_class_mrr"], [(1 + .5 + 1 / 3) / 3] * 3 + [0.75])
    np.testing.assert_allclose(out["chance_global_top5"], 1.0)
    # random scores: pairwise win rate is 0.5, Top-1 and MRR sit at their chance levels
    rng = np.random.default_rng(0)
    lab = np.repeat(np.arange(20), 7)
    r = retrieval_per_trial(rng.normal(size=(20000, 140)), rng.integers(0, 140, 20000), lab)
    assert abs(r["class_pairwise"].mean() - 0.5) < 0.01
    assert abs(r["class_top1"].mean() - r["chance_class_top1"].mean()) < 0.01
    assert abs(r["class_mrr"].mean() - r["chance_class_mrr"].mean()) < 0.01
    assert abs(r["global_mrr"].mean() - r["chance_global_mrr"].mean()) < 0.003


def test_picture_average_bootstrap_pairing_and_derangement():
    ids = np.array([7, 3, 7, 7, 3, 9])
    vals = {"a": np.array([1., 0., 0., 1., 1., 0.5]), "b": np.arange(6.)}
    uniq, table = image_means(vals, ids, ("a", "b"))
    assert uniq.tolist() == [3, 7, 9]
    np.testing.assert_allclose(table, [[0.5, 2.5], [2 / 3, 5 / 3], [0.5, 5.0]])
    x = np.random.default_rng(1).normal(size=(50, 2))
    d1, d2 = bootstrap_means(x, 300, 5), bootstrap_means(x + 1.0, 300, 5)
    np.testing.assert_allclose(d2 - d1, 1.0)               # the same pictures are drawn for every run
    assert d1.shape == (300, 2) and not np.allclose(d1, bootstrap_means(x, 300, 6))
    groups = {(1, 0): [4, 5, 6, 4], (1, 1): [9], (2, 0): [4, 5]}
    m = derange_within_groups(groups, random.Random(3))
    assert set(m) == {((1, 0), 4), ((1, 0), 5), ((1, 0), 6), ((2, 0), 4), ((2, 0), 5)}
    assert all(k[1] != v for k, v in m.items())
    assert sorted(v for k, v in m.items() if k[0] == (1, 0)) == [4, 5, 6]
    assert m == derange_within_groups(groups, random.Random(3))
    np.testing.assert_allclose(cosine_matrix(np.array([[2., 0.]]), np.array([[5., 0.], [0., 1.], [-1., 0.]])), [[1, 0, -1]])


def synthetic(tmp_path, per_split=2):
    n = 3 * per_split
    block, images, clip, classes = smoke._make_synthetic_cvpr2017(tmp_path, n_imgs_per_cls=n)
    split = {key: [] for key in ("train", "val", "test")}
    for i in range(4 * n):                                 # per class: per_split train, validation and test pictures
        split[("train", "val", "test")[(i % n) // per_split]].extend([2 * i, 2 * i + 1])
    sp = block / "ic_split.pt"
    torch.save({"splits": [split]}, sp)
    raw = torch.load(block / "eeg_55_95_std.pth", weights_only=False)
    cache = tmp_path / "clip.pt"
    torch.save(dict(clip_model="tiny-clip", image_variant="sketch", image_names=raw["images"], embeddings=clip), cache)
    data = dict(eeg_dataset=str(block / "eeg_55_95_std.pth"), splits_all_path=str(sp), split_num=0,
                len_min=450, len_max=600, subject=0, time_low=20, time_high=460, image_dir=str(images),
                clip_cache_path=str(cache), clip_model="tiny-clip", image_variant="sketch")
    cfg = dict(protocol="clean", experiment=dict(output_root=str(tmp_path), name="base", seed=42),
               model=dict(in_channels=1, temp_channels=2, out_channels=4, num_classes=len(classes), embedding_size=32,
                          input_width=440, input_height=16, num_temp_layers=2, num_spatial_layers=2, num_residual_blocks=1),
               data=data, train=dict(device="cpu", batch_size=4, epochs=1))
    return cfg, clip


def test_pilot_arms_on_synthetic_data(tmp_path):
    cfg, clip = synthetic(tmp_path)
    base = run_t2t_stage1(cfg, clip)
    assert base["test"]["n"] == 16 and base["init_checkpoint"] is None
    init = base["checkpoint_best"]

    def arm(name, contrast, resume=True, **train):
        c = copy.deepcopy(cfg)
        c["experiment"]["name"] = name
        c["train"].update(epochs=2, init_checkpoint=init, save_epoch_checkpoints=True, skip_test_eval=True, **train)
        if contrast is not None:
            c["train"]["instance_contrastive"] = dict(temperature=TAU, **contrast)
        return run_t2t_stage1(c, clip, resume=resume), c

    def weights(summary, which="checkpoint_last"):
        return torch.load(summary[which], weights_only=False)["model"]

    plain, _ = arm("plain", None)                          # the untouched Stage-1 loss path
    r0, c0 = arm("R0", {"mode": "none"})
    r1z, _ = arm("R1_zero", {"mode": "global", "weight": 0.0})
    r1, _ = arm("R1", {"mode": "global", "weight": 0.5})
    r2, _ = arm("R2", {"mode": "same_class", "weight": 0.5})
    same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
    assert same(weights(plain), weights(r0)) and same(weights(r0), weights(r1z))
    assert not same(weights(r0), weights(r1)) and not same(weights(r0), weights(r2)) and not same(weights(r1), weights(r2))
    for s in (r0, r1, r2):
        assert s["test"] is None and s["init_checkpoint"] == init
        ck = Path(s["checkpoint_last"]).parent
        assert all((ck / f"{stem}_{e:02d}.pt").exists() for stem in ("epoch", "resume_state_epoch") for e in (1, 2))
        assert same(weights(s), torch.load(ck / "epoch_02.pt", weights_only=False)["model"])
        rows = (Path(s["checkpoint_last"].replace("checkpoints", "results")).parent / "metrics.csv").read_text().splitlines()
        assert "train_infonce_same_class" in rows[0] and "val_class_pairwise" in rows[0] and len(rows) == 3
    with pytest.raises(ValueError):
        arm("bad_sha", {"mode": "none"}, init_checkpoint_sha256="0" * 64)
    # candidates: the training bank holds training pictures only, validation pictures only score
    raw = load_raw_cvpr2017(cfg["data"]["eeg_dataset"])
    sets = {}
    for split in ("train", "val", "test"):
        idx, _ = load_split_indices(raw, cfg["data"]["splits_all_path"], split)
        sets[split] = CVPR2017TrialDataset(raw, idx, cfg["data"]["image_dir"], clip, load_captions=False)
    bank = ImageBank.from_dataset(sets["train"])
    train_ids = {int(raw.records[i]["image"]) for i in sets["train"].indices}
    assert set(bank.image_ids) == train_ids and len(bank) == 8 and len(sets["train"]) == 16
    assert not set(bank.image_ids) & {int(raw.records[i]["image"]) for s in ("val", "test") for i in sets[s].indices}
    # eval-mode embedding does not touch the model or the global random stream
    model = ChannelNetEncoder.from_config(torch.load(init, weights_only=False)["model_config"])
    model.load_state_dict(weights(r2))
    model.train()
    torch.manual_seed(9)
    before, stream = state_dict_sha(model.state_dict()), torch.get_rng_state()
    rep = embed_split(model, sets["val"], "cpu", batch_size=5)
    assert model.training and state_dict_sha(model.state_dict()) == before and torch.equal(stream, torch.get_rng_state())
    assert rep["z"].shape == (16, 32) and rep["image_id"].tolist() == [int(raw.records[i]["image"]) for i in sets["val"].indices]
    # a run cut after epoch 1 and continued gives the same weights as an uninterrupted one
    c = copy.deepcopy(c0)
    c["experiment"]["name"] = "R2_cut"
    c["train"]["instance_contrastive"] = dict(mode="same_class", weight=0.5, temperature=TAU)
    c["train"]["epochs"] = 2
    full = run_t2t_stage1(copy.deepcopy(c), clip, resume=True)
    ck = Path(full["checkpoint_last"]).parent
    (ck / "resume_state_epoch_01.pt").rename(ck / "resume_state.pt")
    again = run_t2t_stage1(copy.deepcopy(c), clip, resume=True)
    assert same(weights(full), weights(again)) and same(weights(full), weights(r2))


def test_experiment_actions_on_synthetic_data(tmp_path, monkeypatch):
    import csv, json, shutil
    from types import SimpleNamespace
    from b2l.t2t import ic_experiment as ic
    from b2l.utils import sha256_file

    cfg, clip = synthetic(tmp_path, per_split=4)
    base = run_t2t_stage1(cfg, clip)
    kd = tmp_path / "kd" / "seed42"
    kd.mkdir(parents=True)
    rows = []
    for g in "ABCDE":
        path = tmp_path / f"group_{g}.pt"
        shutil.copyfile(base["checkpoint_best"], path)
        rows.append({"role": f"{g}/stage1/best.pt", "sha256": sha256_file(path), "bytes": 1, "path": str(path)})
    rows.append({"role": "teacher/stage2_shared/projector_best.pt", "sha256": sha256_file(cfg["data"]["clip_cache_path"]),
                 "bytes": 1, "path": cfg["data"]["clip_cache_path"]})
    with open(kd / "checkpoints_sha256.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (kd / "manifest.json").write_text(json.dumps({"shared": {"data": cfg["data"],
        "split_sha256_on_disk": sha256_file(cfg["data"]["splits_all_path"])}}))
    monkeypatch.setattr(ic, "KD_RESULTS", tmp_path / "kd")

    def base_config(seed):
        c = copy.deepcopy(cfg); c["experiment"]["seed"] = seed; return c
    monkeypatch.setattr(ic, "base_config", base_config)
    monkeypatch.setattr(ic, "REPEATS", 200)
    args = SimpleNamespace(seed=42, epochs=2, temperature=TAU, target_ratio=0.2, calibration_batches=3, shuffles=20,
                           shuffle_seed=2023, contrast=["B-C"], no_clip_text=True, arm="R0")
    audit = ic.run_audit(args)
    assert audit["problems"] == [] and audit["picture_overlap"] == {"train&val": 0, "train&test": 0, "val&test": 0}
    assert audit["splits"]["train"]["unique_pictures"] == 16 and audit["train_bank"]["pictures_outside_train"] == 0
    assert all(c["match"] for c in audit["checkpoints"].values())
    rep = ic.run_diagnose(args)
    assert set(rep["runs"]) == set("ABCDE") and rep["runs"]["A"]["trials"] == 32 and rep["runs"]["A"]["pictures"] == 16
    assert rep["contrasts"]["B-A"]["class_pairwise"] == {"mean": 0.0, "ci95": [0.0, 0.0]} and "B-C" in rep["contrasts"]
    assert rep["candidates"]["pictures_per_class"] == {"min": 4, "max": 4, "histogram": {"4": 4}}
    assert rep["runs"]["A"]["chance"]["chance_class_top1"] == 0.25
    assert rep["class_mean_control"]["metrics"]["class_pairwise"]["mean"] == 0.5     # by construction
    assert rep["runs"]["A"]["shuffle_control"]["eligible_trials"] == 32
    assert set(rep["runs"]["A"]["per_subject"]) == {"subject-1", "subject-2"}
    out = tmp_path / "results/t2t/ic_seed42"
    per_trial = (out / "diagnosis_baseline_groups/per_trial_A.csv").read_text().splitlines()
    assert len(per_trial) == 33 and (out / "diagnosis_baseline_groups/diagnosis.md").exists()
    assert all(r.split(",")[2] != r.split(",")[-1] for r in per_trial[1:])          # never its own picture
    cal = ic.run_calibrate(args)
    assert cal["n_batches"] == 3 and cal["model_state_sha256_before"] == cal["model_state_sha256_after"]
    assert cal["train_bank"]["sha256"] == audit["train_bank"]["sha256"] == rep["train_bank"]["sha256"]
    finals = {}
    for arm in ("R0", "R1", "R2"):
        args.arm = arm
        finals[arm] = torch.load(ic.run_train(args), weights_only=False)
    names = {a: r["name"] for a, r in ic.arm_runs(args).items()}
    assert len(set(names.values())) == 3 and all(n.startswith(f"ic_{a}_s42_") for a, n in names.items())
    c1 = finals["R1"]["config"]["train"]
    assert c1["instance_contrastive"]["weight"] == pytest.approx(cal["weights"]["global"]["lambda"])
    assert finals["R2"]["config"]["train"]["instance_contrastive"]["weight"] == pytest.approx(cal["weights"]["same_class"]["lambda"])
    assert c1["init_checkpoint_sha256"] == rows[0]["sha256"] and c1["skip_test_eval"] and c1["epochs"] == 2
    strip = lambda t: {k: v for k, v in t.items() if k not in ("instance_contrastive",)}
    assert strip(finals["R0"]["config"]["train"]) == strip(c1) == strip(finals["R2"]["config"]["train"])
    args.contrast = None
    cmp = ic.run_compare(args)
    assert list(cmp["runs"]) == ["A_init", "R0", "R1", "R2"] and cmp["reference"] == "R0"
    assert {"A_init-R0", "R1-R0", "R2-R0", "R2-R1"} <= set(cmp["contrasts"])
    assert cmp["runs"]["A_init"]["sha256"] == rows[0]["sha256"]
    args.arm = "R1"                                        # a finished arm is skipped, not retrained
    assert torch.equal(torch.load(ic.run_train(args), weights_only=False)["model"]["projector.weight"],
                       finals["R1"]["model"]["projector.weight"])

    # ---- Stage 3 and the paired captions of two arms (tiny decoder) ----
    from transformers import GPT2Config, GPT2LMHeadModel
    from b2l.t2t import ic_generation as icg, token_kd, train_stage23
    from b2l.t2t.projector_lm import Thought2TextProjectorLM

    tok = smoke._MiniTokenizer(["cat", "dog", "sits", "on", "grass", "A"])
    tok.convert_ids_to_tokens = lambda ids: [tok.id2tok[i] for i in ids]
    llm = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok.vocab), n_embd=16, n_head=2, n_layer=1, n_positions=160,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    pair = (llm, tok)
    monkeypatch.setattr(token_kd, "load_frozen_llm", lambda *a, **kw: pair)
    monkeypatch.setattr(train_stage23, "load_frozen_llm", lambda *a, **kw: pair)
    llm_cfg = copy.deepcopy(cfg)
    llm_cfg["experiment"]["tag"] = "teacher"
    llm_cfg.update(llm=dict(name="tiny", device="cpu", dtype="float32"), decoding=dict(max_new_tokens=2),
                   stage1={"checkpoint": base["checkpoint_best"]})
    llm_cfg["train"].update(epochs_eeg=1, epochs_image=1)
    teacher = train_stage23.run_t2t_stage23(copy.deepcopy(llm_cfg), llm_and_tok=pair, clip_embeddings=clip, stage2_only=True)
    with open(kd / "checkpoints_sha256.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["role"].startswith("teacher")]
    rows.append({"role": "teacher/stage2_shared/projector_best.pt", "sha256": teacher["sha256"], "bytes": 1,
                 "path": teacher["checkpoint"]})
    with open(kd / "checkpoints_sha256.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    monkeypatch.setattr(icg, "load_config", lambda path: copy.deepcopy(llm_cfg))
    monkeypatch.setattr(icg, "base_config", base_config)
    args.pair_seed, args.limit = 2023, None
    files = {}
    for arm in ("R0", "R2"):
        args.arm = arm
        icg.run_adapt(args)
        files[arm] = [json.loads(x) for x in icg.run_controls(args).read_text().splitlines()]
        meta = json.loads(icg.run_controls(args).with_suffix(".meta.json").read_text())      # second call: file exists
        assert meta["fixed_classifier_arm"] == "R0" and meta["teacher"] == teacher["sha256"]
        assert meta["student"] == sha256_file(ic.arm_runs(args)[arm]["final"])
    key = lambda rows: [(r["record_idx"], r["image_id"], r["foil_id"], r["donor_id"], r["fixed_label"]) for r in rows]
    assert key(files["R0"]) == key(files["R2"])            # same trials, foils, donors and prompts for both arms
    assert len(files["R0"]) == 32 and all(len({r["image_id"], r["foil_id"], r["donor_id"]}) == 3 for r in files["R0"])
    assert all(r["standard"] == r["matched"] for r in files["R0"])                 # R0's own label is the fixed label
    assert all(isinstance(r[c], str) for r in files["R2"] for c in ("standard", "matched", "swapped"))
    assert all(Path(r["foil_path"]).name != Path(r["image_path"]).name for r in files["R2"])
    # a cancelled run continues from the rows already written and ends with the same file
    target = icg.run_controls(args)
    full = target.read_text()
    partial = target.with_name(target.name.replace(".jsonl", ".partial.jsonl"))
    partial.write_text("".join(full.splitlines(keepends=True)[:7]))
    target.unlink()
    assert icg.run_controls(args).read_text() == full and not partial.exists()


def test_pairing_keeps_target_donor_and_foil_apart():
    from b2l.t2t.ic_generation import build_pairing

    trials, rec = [], 0
    for label, n in ((0, 5), (1, 3), (2, 2), (3, 1)):      # pictures per class
        for k in range(n):
            for sub in (1, 2, 3):
                if label == 1 and sub == 3 and k > 0:
                    continue                               # subject 3 saw a single picture of class 1
                trials.append({"record_idx": rec, "subject": sub, "image_id": 100 * label + k, "label": label})
                rec += 1
    p = build_pairing(trials, 2023)
    rows = {r["record_idx"]: r for r in p["rows"]}
    by_image = {}
    for r in p["rows"]:
        assert len({r["image_id"], r["foil_id"], r["donor_id"]}) == 3
        assert r["foil_id"] // 100 == r["donor_id"] // 100 == r["label"]
        assert by_image.setdefault(r["image_id"], r["foil_id"]) == r["foil_id"]      # one foil per target picture
        seen = {t["image_id"] for t in trials if t["subject"] == r["subject"]}
        assert r["donor_id"] in seen                                                   # the same subject saw the donor
    assert p["excluded"] == {"class has one validation picture": 3, "subject saw one picture of the class": 1,
                             "the only possible donor is the scoring foil": 6}
    assert p["eligible"] == len(trials) - 10 == len(rows) and p["candidates"] == len(trials)
    assert {r["label"] for r in p["rows"]} == {0, 1}
    assert sorted(map(str, p["rows"])) == sorted(map(str, build_pairing(list(reversed(trials)), 2023)["rows"]))
    assert sorted(map(str, p["rows"])) != sorted(map(str, build_pairing(trials, 7)["rows"]))
