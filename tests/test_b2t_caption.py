"""Unified protocol, M5: prompt layout, loss mask, label handling, controls, resume. A fake LLM stands in for
the real one: one-hot embeddings, and at every position it predicts (input token + 1) % V."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l import caption_systems as cs  # noqa: E402
from b2l.label_path import (EEG_RETRIEVAL, LabelLeakError, LabelSet, ground_truth_labels, label_correct,  # noqa: E402
                            predict_labels, user_content)
from b2l.models import LinearAdapter  # noqa: E402

V = 16
WORDS = ["<pad>", "<end>", "user", "assistant", "describe", "cat", "dog", "big", "bird", "a", "on", "mat", "sits", "x", "y", "z"]


class _Tok:
    """Whitespace tokenizer over WORDS; no chat template (plain prompt)."""
    eos_token, pad_token_id, chat_template = "<end>", 0, None

    def __call__(self, text, add_special_tokens=False):
        one = isinstance(text, str)
        ids = [[WORDS.index(w) for w in t.split()] for t in ([text] if one else text)]
        return {"input_ids": ids[0] if one else ids}

    def convert_tokens_to_ids(self, t):
        return WORDS.index(t)

    def convert_ids_to_tokens(self, ids):
        return [WORDS[i] for i in ids]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(WORDS[i] for i in ids)


class _FakeLLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(V, V)
        with torch.no_grad():
            self.emb.weight.copy_(torch.eye(V))
        self.calls = []

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds, attention_mask, use_cache=False):
        self.calls.append((inputs_embeds.detach().clone(), attention_mask.clone()))
        return SimpleNamespace(logits=30.0 * torch.roll(inputs_embeds, shifts=1, dims=-1))


def _setup(template="{soft} {label} {instruction}"):
    tok = _Tok()
    builder = cs.PromptBuilder(tok, {"instruction": "describe", "label_template": template, "use_chat_template": False})
    lm = cs.PromptLM(_FakeLLM(), tok, torch.device("cpu"), builder.end_id)
    return tok, builder, lm


def _tokens(x):
    return x.argmax(-1).tolist()


def test_user_content_layouts():
    assert user_content("describe", None, True, "<<EEG>>") == "<<EEG>>describe"            # same layout as stage 6
    assert user_content("describe", "big cat", True, "<<EEG>>") == "<<EEG>>big cat describe"
    assert user_content("describe", "big cat", False, "<<EEG>>") == "big cat describe"       # ONLY_OBJ: no placeholder left
    assert user_content("describe", None, False, "<<EEG>>") == "describe"


def test_context_is_left_padded_and_loss_only_on_caption_tokens():
    tok, builder, lm = _setup()
    lefts, rights = builder.batch(["big cat", "dog"], with_soft=True)
    assert lefts == [[], []] and [WORDS[i] for i in rights[0]] == ["big", "cat", "describe"]
    soft = torch.zeros(2, 1, V)
    soft[:, :, 13] = 1.0                                                   # soft token "looks like" x
    x, attn = lm.context(soft, lefts, rights)
    assert x.shape == (2, 4, V)                                           # longest row: soft + 3 prompt tokens
    assert [WORDS[i] for i in _tokens(x[0])] == ["x", "big", "cat", "describe"]
    assert [WORDS[i] for i in _tokens(x[1])][1:] == ["x", "dog", "describe"]
    assert attn.tolist() == [[1, 1, 1, 1], [0, 1, 1, 1]]                   # shorter label: padding on the left, masked
    cap = torch.tensor([[5, 6, 1], [5, 1, 1]])                             # "cat dog <end>" / "cat <end>" + padding
    lens = torch.tensor([3, 2])
    nll, rows, correct = lm.nll(x, attn, cap, lens)
    full_x, full_attn = lm.llm.calls[-1]
    assert full_x.shape[1] == 4 + 3 and full_attn[1].tolist() == [0, 1, 1, 1, 1, 1, 0]
    assert nll.shape == (5,) and rows.tolist() == [0, 0, 0, 1, 1]         # 3 + 2 caption tokens scored, nothing else
    # first caption token is predicted from the LAST prompt token of each row (describe=4 -> 5), also in the padded row
    assert correct.tolist()[0] is True and correct.tolist()[3] is True


def test_reference_nll_changes_with_the_label_only_through_the_prompt():
    tok, builder, lm = _setup()
    adapter = LinearAdapter(4, V, n_tokens=2)
    z = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    cap = torch.tensor([[5, 1], [5, 1], [5, 1]])
    lens = torch.tensor([2, 2, 2])
    res, per = cs.reference_nll(lm, builder, adapter, z, ["cat", "big dog", None], cap, lens, batch_size=2)
    assert per.shape == (3,) and np.isfinite(per).all()
    res0, _ = cs.reference_nll(lm, builder, adapter, None, ["cat", "big dog", None], cap, lens, batch_size=3)   # no soft tokens
    assert lm.llm.calls[-1][0].shape[1] == 3 + 2                          # longest prompt "big dog describe" + caption


def test_gradient_reaches_only_the_adapter():
    # the fake LLM predicts from the previous position only, so the soft tokens are placed last in the prompt
    tok, builder, lm = _setup(template="{label} {instruction} {soft}")
    adapter = LinearAdapter(4, V, n_tokens=2)
    lefts, rights = builder.batch(["cat", "big dog"], True)
    assert rights == [[], []] and [WORDS[i] for i in lefts[1]] == ["big", "dog", "describe"]
    x, attn = lm.context(adapter(torch.randn(2, 4)), lefts, rights)
    nll, _, _ = lm.nll(x, attn, torch.tensor([[5, 1], [6, 1]]), torch.tensor([2, 2]))
    nll.mean().backward()
    assert adapter.proj.weight.grad is not None and float(adapter.proj.weight.grad.abs().sum()) > 0
    assert lm.emb.weight.grad is None


def test_predicted_labels_come_from_the_gallery_and_true_labels_are_refused():
    cand = torch.eye(3)
    z = torch.tensor([[0.1, 0.9, 0.0], [0.0, 0.1, 0.9], [0.9, 0.1, 0.0]])
    pred = predict_labels(z, cand, ["cat", "dog", "big_bird2"], gallery="3 test pictures")
    assert pred.labels == ["dog", "big bird", "cat"] and pred.source == EEG_RETRIEVAL and pred.index == [1, 2, 0]
    assert label_correct(pred, ["dog", "cat", "cat"]) == [True, False, True]
    with pytest.raises(ValueError):
        LabelSet(["a"], EEG_RETRIEVAL)                                    # retrieval labels must name their gallery
    truth = ground_truth_labels(["cat", "dog", "bird"])
    tok, builder, lm = _setup()
    adapter = LinearAdapter(3, V)
    plan = [{"system": "ALL", "soft": "real", "label": "pred", "uses_ground_truth": False, "uses_test_image": False, "paper_ablation": True}]
    with pytest.raises(LabelLeakError):                                   # true labels passed off as predictions
        cs.generate_systems(lm, builder, adapter, z, z[:1], ["cat", "dog", "bird"], [0, 1, 2], plan,
                            {"max_new_tokens": 2, "use_cache": False}, {}, labels_pred=truth)


def test_systems_put_the_predicted_label_in_the_prompt_and_keep_it_fixed_when_only_the_vector_is_shuffled():
    tok, builder, lm = _setup()
    adapter = LinearAdapter(3, V)
    with torch.no_grad():                                                 # soft token = token of the vector's largest coordinate
        adapter.proj.weight.zero_()
        adapter.proj.bias.zero_()
        adapter.proj.weight[13, 0] = adapter.proj.weight[14, 1] = adapter.proj.weight[15, 2] = 1.0
    z = torch.eye(3)
    concepts = ["cat", "dog", "bird"]                                     # truth
    pred = LabelSet(["dog", "dog", "cat"], EEG_RETRIEVAL, "g")            # mostly wrong on purpose
    plan = cs.system_plan(label_trained=True, has_image_reference=True)
    seen = {}

    def run(p):
        lm.llm.calls.clear()
        rows = cs.generate_systems(lm, builder, adapter, z, z[:1], concepts, [10, 11, 12], [p], {"max_new_tokens": 1, "batch_size": 3, "use_cache": False},
                                   {"protocol": "t"}, labels_pred=pred, labels_true=ground_truth_labels(concepts), z_image=z)
        first = lm.llm.calls[0][0]
        seen[p["system"]] = [[WORDS[i] for i, a in zip(_tokens(first[b]), lm.llm.calls[0][1][b]) if a] for b in range(3)]
        return rows

    rows = {p["system"]: run(p) for p in plan}
    assert seen["ALL"] == [["x", "dog", "describe"], ["y", "dog", "describe"], ["z", "cat", "describe"]]
    fixed, joint = seen["ALL:shuffled_vec_fixed_label"], seen["ALL:shuffled_joint"]
    assert [r[1] for r in fixed] == ["dog", "dog", "cat"]                 # labels unchanged
    assert [r[0] for r in fixed] != ["x", "y", "z"] and sorted(r[0] for r in fixed) == ["x", "y", "z"]   # vectors moved
    donor = {"x": "dog", "y": "dog", "z": "cat"}
    assert all(r[1] == donor[r[0]] for r in joint)                        # joint shuffle: label travels with its vector
    assert seen["ONLY_OBJ"] == [["dog", "describe"], ["dog", "describe"], ["cat", "describe"]]          # no soft token
    assert seen["ONLY_EEG"] == [["x", "describe"], ["y", "describe"], ["z", "describe"]]                # no label
    assert [r[1] for r in seen["ref:oracle_label"]] == ["cat", "dog", "bird"]
    for name, rs in rows.items():
        flags = {(r["uses_ground_truth"], r["label_source"]) for r in rs}
        if name == "ref:oracle_label":
            assert flags == {(1, "ground_truth")}
        else:
            assert all(g == 0 and s != "ground_truth" for g, s in flags), name
    assert [r["label_correct"] for r in rows["ALL"]] == [0, 1, 0] and [r["sample_id"] for r in rows["ALL"]] == [10, 11, 12]
    assert "reference" not in rows["ALL"][0]
    # the four paper settings are caption sets of this one adapter; the random-embedding setting keeps the label and drops the vector
    assert {n for n, rs in rows.items() if rs[0]["paper_ablation"] == 1} == {"ALL", "ONLY_OBJ", "ONLY_EEG", "OBJ+RAND_EMB"}
    assert [r[-2:] for r in seen["OBJ+RAND_EMB"]] == [["dog", "describe"], ["dog", "describe"], ["cat", "describe"]]
    assert {r["soft_input"] for r in rows["OBJ+RAND_EMB"]} == {"random"} and {r["label_source"] for r in rows["ONLY_EEG"]} == {"none"}
    const = seen["ALL:constant_mean_fixed_label"]
    assert len({r[0] for r in const}) == 1 and [r[1] for r in const] == ["dog", "dog", "cat"]      # one vector for all, labels kept


def test_plans_mark_reference_systems():
    for label in (False, True):
        for p in cs.system_plan(label, True) + cs.image_plan(label):
            assert p["system"].startswith("ref:") == bool(p["uses_ground_truth"] or p["uses_test_image"])
    names = [p["system"] for p in cs.system_plan(True, False)]
    assert {"ALL", "ONLY_OBJ", "ONLY_EEG", "OBJ+RAND_EMB", "ALL:shuffled_vec_fixed_label", "ALL:shuffled_joint",
            "ALL:constant_mean_fixed_label"} <= set(names)
    # an adapter trained without labels is its own system: none of its caption sets carries a paper-ablation name
    plain = cs.system_plan(False, True)
    assert [p["system"] for p in plain] == ["eeg:real", "eeg:shuffled_vec", "eeg:constant_mean", "ref:image_feature"]
    assert not any(p["paper_ablation"] for p in plain + cs.image_plan(True))


def test_recenter_and_input_noise():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(50, 8) + 3.0, dim=-1)
    y = torch.nn.functional.normalize(torch.randn(50, 8) - 3.0, dim=-1)
    r = cs.recenter(z, z.mean(0), y.mean(0))
    assert torch.allclose(r.norm(dim=-1), torch.ones(50), atol=1e-5)
    assert float((r.mean(0) - y.mean(0)).norm()) < float((z.mean(0) - y.mean(0)).norm()) * 0.2
    assert cs.add_input_noise(z, None, torch.Generator()) is z
    n = cs.add_input_noise(z, {"prob": 1.0, "sigma_min": 0.5, "sigma_max": 0.5}, torch.Generator().manual_seed(1))
    assert torch.allclose(n.norm(dim=-1), torch.ones(50), atol=1e-5)
    assert 0.3 < float((n - z).norm(dim=-1).mean()) < 0.7                 # relative size sigma, before renormalising


def _train_data(n_tr=24, n_va=6, d=5, labels=True):
    g = torch.Generator().manual_seed(0)
    z_tr = torch.nn.functional.normalize(torch.randn(n_tr, d, generator=g), dim=-1)
    z_va = torch.nn.functional.normalize(torch.randn(n_va, d, generator=g), dim=-1)
    cap = lambda n: torch.tensor([[5, 6, 1]] * n)                          # noqa: E731
    data = {"z_tr": z_tr, "z_va": z_va, "cap_tr": cap(n_tr), "len_tr": torch.full((n_tr,), 3), "cap_va": cap(n_va),
            "len_va": torch.full((n_va,), 3), "concepts_va": ["cat", "dog", "bird"] * (n_va // 3), "data_id": "t"}
    if labels:
        data.update({"labels_tr": ["cat", "big dog"] * (n_tr // 2), "labels_va_infer": ["dog"] * n_va, "labels_va_true": ["cat"] * n_va})
    return data


SPEC = {"n_soft_tokens": 2, "seed": 3, "eval": {"batch_size": 4},
        "train": {"epochs": 3, "batch_size": 4, "lr": 1e-2, "warmup_steps": 1, "min_lr_ratio": 0.1, "lr_schedule": "cosine",
                  "eval_every_steps": 3, "select_by": "val_loss", "early_stop": {"patience": 0}, "resume": True,
                  "input_noise": {"prob": 0.5, "sigma_min": 0.1, "sigma_max": 0.3}}}


def test_training_writes_diagnostics_and_an_interrupted_run_resumes_to_the_same_weights(tmp_path, monkeypatch):
    log = logging.getLogger("t")
    tok, builder, lm = _setup()
    full = cs.train_adapter(lm, builder, _train_data(), SPEC, tmp_path / "a", tmp_path / "a_ck", log)
    rows = cs.read_csv_rows(tmp_path / "a" / "metrics.csv")
    assert {"val_loss", "val_loss_shuffled_vec", "val_loss_meanvec", "val_gap_shuffled_vec", "val_loss_true_label"} <= set(rows[0])
    assert full["steps_run"] == 18 and full["use_label"] is True and full["data_scope"].startswith("training and validation")
    w_full = torch.load(tmp_path / "a_ck" / "adapter_last.pt", weights_only=False)["adapter"]["proj.weight"]

    # same run, killed after 8 optimizer steps, then started again
    tok, builder, lm = _setup()
    real_step, n = torch.optim.AdamW.step, {"k": 0}

    def step(self, *a, **k):
        if n["k"] == 8:
            raise KeyboardInterrupt
        n["k"] += 1
        return real_step(self, *a, **k)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    with pytest.raises(KeyboardInterrupt):
        cs.train_adapter(lm, builder, _train_data(), SPEC, tmp_path / "b", tmp_path / "b_ck", log)
    monkeypatch.setattr(torch.optim.AdamW, "step", real_step)
    assert torch.load(tmp_path / "b_ck" / "adapter_last.pt", weights_only=False)["step"] == 6       # last evaluation before the kill
    res = cs.train_adapter(lm, builder, _train_data(), SPEC, tmp_path / "b", tmp_path / "b_ck", log)
    w_res = torch.load(tmp_path / "b_ck" / "adapter_last.pt", weights_only=False)["adapter"]["proj.weight"]
    assert res["steps_run"] == 18 and torch.allclose(w_full, w_res, atol=1e-6)
    assert len(cs.read_csv_rows(tmp_path / "b" / "metrics.csv")) == len(rows)

    # a checkpoint of another configuration is not silently continued
    other = {**SPEC, "train": {**SPEC["train"], "lr": 5e-3}}
    with pytest.raises(ValueError):
        cs.train_adapter(lm, builder, _train_data(), other, tmp_path / "b", tmp_path / "b_ck", log)


def test_training_without_label_uses_the_plain_prompt(tmp_path):
    tok, builder, lm = _setup()
    spec = {**SPEC, "train": {**SPEC["train"], "epochs": 1, "input_noise": None}}
    s = cs.train_adapter(lm, builder, _train_data(labels=False), spec, tmp_path / "o", tmp_path / "ck", logging.getLogger("t"))
    assert s["use_label"] is False and "val_loss_true_label" not in s["best_metrics"] and s["stop_reason"] == "max_epochs"
    capped = {**spec, "train": {**spec["train"], "max_steps": 4, "eval_every_steps": 2}}
    c = cs.train_adapter(lm, builder, _train_data(labels=False), capped, tmp_path / "c", tmp_path / "c_ck", logging.getLogger("t"))
    assert c["steps_run"] == 4 and c["stop_reason"] == "max_steps" and c["eval_seconds_mean"] is not None
    assert s["prompt_example"]["rendered"] == "<<EEG>>describe\n"


def test_loss_scope_prompt_and_caption_adds_the_prompt_text_but_never_the_soft_positions(tmp_path):
    tok, builder, lm = _setup()
    lefts, rights = builder.batch(["big cat", "dog"], with_soft=True)
    soft = torch.zeros(2, 2, V)
    soft[:, :, 13] = 1.0
    x, attn = lm.context(soft, lefts, rights)
    tgt = lm.prompt_targets(lefts, rights, 2)
    assert tgt.shape == attn.shape
    assert tgt.tolist() == [[-100, -100, 7, 5, 4], [-100, -100, -100, 6, 4]]     # soft and padding positions are not targets
    cap, lens = torch.tensor([[5, 6, 1], [5, 1, 1]]), torch.tensor([3, 2])
    nll_c, rows_c, _ = lm.nll(x, attn, cap, lens)
    nll_p, rows_p, _, prompt = lm.nll_with_prompt(x, attn, cap, lens, tgt)
    assert torch.allclose(nll_c, nll_p) and rows_c.tolist() == rows_p.tolist()   # the caption part is the same quantity
    assert prompt.numel() == 3 + 2                                               # "big cat describe" + "dog describe"

    data, log = _train_data(), logging.getLogger("t")
    spec = lambda scope: {**SPEC, "train": {**SPEC["train"], "epochs": 1, "input_noise": None, "loss_scope": scope}}   # noqa: E731
    a = cs.train_adapter(lm, builder, data, spec("caption"), tmp_path / "a", tmp_path / "a_ck", log)
    b = cs.train_adapter(lm, builder, data, spec("prompt_and_caption"), tmp_path / "b", tmp_path / "b_ck", log)
    assert a["loss_scope"] == "caption" and b["loss_scope"] == "prompt_and_caption"
    # validation loss is the caption loss in both cases, so the two runs stay comparable
    assert set(a["best_metrics"]) == set(b["best_metrics"])
    wa = torch.load(tmp_path / "a_ck" / "adapter_last.pt", weights_only=False)["adapter"]["proj.weight"]
    wb = torch.load(tmp_path / "b_ck" / "adapter_last.pt", weights_only=False)["adapter"]["proj.weight"]
    assert not torch.allclose(wa, wb)                                            # the extra term really changes training
    with pytest.raises(ValueError):                                              # a checkpoint of the other loss is not continued
        cs.train_adapter(lm, builder, data, spec("prompt_and_caption"), tmp_path / "a", tmp_path / "a_ck", log)
