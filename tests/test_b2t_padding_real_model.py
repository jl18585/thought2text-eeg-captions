"""Left padding with a real transformer of the Qwen2 family (rotary positions, random tiny weights, built
locally): a row must get the same loss and the same greedy caption whether it is run alone or inside a batch
whose other rows have longer prompts. This is what makes per-sample labels in the prompt safe to batch."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l import caption_systems as cs  # noqa: E402
from b2l.models import LinearAdapter  # noqa: E402
from b2l.tiny_llm import build_tiny_llm  # noqa: E402


def _qwen2_tiny(vocab: int):
    try:
        from transformers import Qwen2Config, Qwen2ForCausalLM
    except ImportError:
        pytest.skip("this transformers version has no Qwen2 classes")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, max_position_embeddings=128)
    m = Qwen2ForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


def test_padded_batch_equals_single_rows():
    texts = ["A cat on the mat .", "Two big dogs in a park .", "aircraft carrier", "cat", "Describe the image in one sentence ."]
    _, tok = build_tiny_llm(texts)
    llm = _qwen2_tiny(len(tok))
    builder = cs.PromptBuilder(tok, {"instruction": "Describe the image in one sentence .", "use_chat_template": True})
    lm = cs.PromptLM(llm, tok, torch.device("cpu"), builder.end_id)
    torch.manual_seed(1)
    adapter = LinearAdapter(6, lm.hidden, n_tokens=3)
    z = torch.nn.functional.normalize(torch.randn(3, 6), dim=-1)
    labels = ["aircraft carrier", "cat", None]                              # three different prompt lengths
    cap, lens, _ = cs.tokenize_refs(tok, ["A cat on the mat .", "Two big dogs in a park .", "A cat on the mat ."], builder.end_id, 16)

    lefts, rights = builder.batch(labels, True)
    assert len({len(r) for r in rights}) == 3
    x, attn = lm.context(adapter(z), lefts, rights)
    assert attn.sum(1).tolist() != [attn.shape[1]] * 3                      # some rows are padded
    nll, rows, _ = lm.nll(x, attn, cap, lens)
    toks, _, logps = lm.greedy(x, attn, 5)
    for i in range(3):
        xi, ai = lm.context(adapter(z[i:i + 1]), lefts[i:i + 1], rights[i:i + 1])
        assert int(ai.sum()) == ai.shape[1]                                 # alone: no padding
        nll_i, _, _ = lm.nll(xi, ai, cap[i:i + 1], lens[i:i + 1])
        assert torch.allclose(nll[rows == i], nll_i, atol=1e-4), i
        toks_i, _, logps_i = lm.greedy(xi, ai, 5)
        assert toks_i[0] == toks[i] and torch.allclose(torch.tensor(logps_i[0]), torch.tensor(logps[i]), atol=1e-4), i

    # the label is really in the prompt: another label changes the loss of the same sample
    _, per_a = cs.reference_nll(lm, builder, adapter, z[:1], ["cat"], cap[:1], lens[:1], 1)
    _, per_b = cs.reference_nll(lm, builder, adapter, z[:1], ["aircraft carrier"], cap[:1], lens[:1], 1)
    assert abs(float(per_a[0]) - float(per_b[0])) > 1e-6
    # and the rendered prompt has the label between the soft tokens and the instruction, inside the user turn
    r = builder.describe("cat", True)
    assert r["rendered"].startswith("<|im_start|>user\n" + cs.SOFT + "cat Describe") and r["rendered"].endswith("<|im_start|>assistant\n")


def test_cached_decoding_equals_decoding_without_cache():
    """Key/value-cache decoding must give the captions of the plain re-encode-everything loop, row by row, for
    left-padded prompts of different length, for 1 and for 16 soft tokens, and after rows have ended."""
    texts = ["A cat on the mat .", "Two big dogs in a park .", "aircraft carrier", "cat", "Describe this image in one sentence :"]
    _, tok = build_tiny_llm(texts)
    llm = _qwen2_tiny(len(tok))
    builder = cs.PromptBuilder(tok, {"instruction": "Describe this image in one sentence :", "system": "You are a helpful assistant .",
                                     "use_chat_template": True})
    lm = cs.PromptLM(llm, tok, torch.device("cpu"), builder.end_id)
    labels = ["aircraft carrier", "cat", None, "cat"]
    for k in (1, 16):
        torch.manual_seed(k)
        adapter = LinearAdapter(6, lm.hidden, n_tokens=k)
        z = torch.nn.functional.normalize(torch.randn(4, 6), dim=-1)
        lefts, rights = builder.batch(labels, True)
        x, attn = lm.context(adapter(z), lefts, rights)
        assert x.shape[1] == max(len(a) + len(b) for a, b in zip(lefts, rights)) + k
        t_ref, r_ref, lp_ref = lm.greedy(x, attn, 12)
        t_kv, r_kv, lp_kv = lm.greedy_cached(x, attn, 12)
        assert t_kv == t_ref and r_kv == r_ref, k
        for a, b in zip(lp_kv, lp_ref):
            assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-4)
        chk = cs.cache_check(lm, builder, adapter, z, labels, 12)
        assert chk["n"] == 4 and chk["identical_captions"] == 4 and chk["max_abs_logprob_diff_on_identical"] < 1e-4
    # no soft tokens at all (ONLY_OBJ): text-only prompt
    lefts, rights = builder.batch(labels[:2], False)
    x, attn = lm.context(None, lefts, rights)
    assert lm.greedy_cached(x, attn, 8)[0] == lm.greedy(x, attn, 8)[0]


def test_greedy_with_repetition_penalty_equals_transformers_generate():
    """The decoding of the Thought2Text main script is `generate(inputs_embeds=..., do_sample=False,
    repetition_penalty=1.1)`: every token a row has already generated is penalised, the prompt is not (there
    are no prompt ids). Our two loops, run on a left-padded batch, must choose the tokens that call chooses
    for each row on its own. (The reference is taken row by row, without padding: transformers 5.x skips the
    first p generated tokens of a row that has p padding positions when it is given embeddings, which is not
    the rule of the 4.x releases the paper's code ran on.)"""
    texts = ["A cat on the mat .", "Two big dogs in a park .", "aircraft carrier", "cat", "Describe this image in one sentence :"]
    _, tok = build_tiny_llm(texts)
    llm = _qwen2_tiny(len(tok))
    builder = cs.PromptBuilder(tok, {"instruction": "Describe this image in one sentence :", "use_chat_template": True})
    lm = cs.PromptLM(llm, tok, torch.device("cpu"), builder.end_id)
    torch.manual_seed(5)
    adapter = LinearAdapter(6, lm.hidden, n_tokens=1)
    z = torch.nn.functional.normalize(torch.randn(4, 6), dim=-1)
    labels = ["aircraft carrier", "cat", None, "cat"]
    lefts, rights = builder.batch(labels, True)
    x, attn = lm.context(adapter(z), lefts, rights)
    assert int((attn == 0).sum()) > 0                                         # the batch is padded
    n, plain, differs = 12, None, False
    for pen in (1.0, 1.1, 1.5):
        ours, reasons, _ = lm.greedy(x, attn, n, pen)
        cached, reasons_c, _ = lm.greedy_cached(x, attn, n, pen)
        assert ours == cached and reasons == reasons_c
        for b in range(4):
            xb, ab = lm.context(adapter(z[b:b + 1]), lefts[b:b + 1], rights[b:b + 1])
            row = llm.generate(inputs_embeds=xb, attention_mask=ab, do_sample=False, max_new_tokens=n, repetition_penalty=pen,
                               eos_token_id=lm.end_id, pad_token_id=lm.pad_id)[0].tolist()
            row = row[:row.index(lm.end_id)] if lm.end_id in row else row
            assert row == ours[b], (pen, b)
        plain = ours if pen == 1.0 else plain
        differs = differs or ours != plain
    assert differs                                                           # the penalty is really applied


# ---- ported from feat/repro-system (8430f61): left-padded KV-cache decoding with explicit positions ----------
TEXTS = ["A cat on the mat .", "Two big dogs in a park .", "aircraft carrier", "fire hydrant", "cat", "bench",
         "Describe this image in one sentence :"]


def _lm(arch: str):
    gpt2, tok = build_tiny_llm(TEXTS)                                     # GPT-2: learned ABSOLUTE positions
    llm = gpt2 if arch == "gpt2" else _qwen2_tiny(len(tok))               # Qwen2: rotary positions, grouped-query attention
    builder = cs.PromptBuilder(tok, {"instruction": "Describe this image in one sentence :", "system": "You are a helpful assistant .",
                                     "use_chat_template": True})
    return cs.PromptLM(llm, tok, torch.device("cpu"), builder.end_id), builder


@pytest.mark.parametrize("arch", ["gpt2", "qwen2"])
@pytest.mark.parametrize("setting", ["ALL", "ONLY_OBJ", "ONLY_EEG"])
@pytest.mark.parametrize("k", [1, 16])
def test_padded_cached_batch_equals_every_row_run_alone(arch, setting, k):
    """A row of a left-padded batch must get the loss and the caption it gets when run alone, for a model with
    absolute positions as well as a rotary one, for the three prompt layouts of the paper settings, with and
    without the key/value cache. This only holds because positions are counted over the real tokens of a row."""
    lm, builder = _lm(arch)
    assert lm.explicit_positions
    torch.manual_seed(11)
    adapter = LinearAdapter(6, lm.hidden, n_tokens=k)
    z = torch.nn.functional.normalize(torch.randn(6, 6), dim=-1)
    labels = [None] * 6 if setting == "ONLY_EEG" else ["cat", "aircraft carrier", "fire hydrant", "cat", "aircraft carrier", "bench"]
    soft = None if setting == "ONLY_OBJ" else adapter(z)
    lefts, rights = builder.batch(labels, soft is not None)
    x, attn = lm.context(soft, lefts, rights)
    if setting != "ONLY_EEG":
        assert int((attn == 0).sum()) > 0                                  # labels of different length -> padding
    cap, lens, _ = cs.tokenize_refs(lm.tok, ["A cat on the mat .", "Two big dogs in a park ."] * 3, builder.end_id, 16)
    nll, rows, _ = lm.nll(x, attn, cap, lens)
    t_kv, r_kv, lp_kv = lm.greedy_cached(x, attn, 10, 1.1)
    t_no, r_no, lp_no = lm.greedy(x, attn, 10, 1.1)
    for i in range(6):
        xi, ai = lm.context(None if soft is None else soft[i:i + 1], lefts[i:i + 1], rights[i:i + 1])
        nll_i, _, _ = lm.nll(xi, ai, cap[i:i + 1], lens[i:i + 1])
        assert torch.allclose(nll[rows == i], nll_i, atol=1e-4), (arch, setting, i)
        t_i, r_i, lp_i = lm.greedy(xi, ai, 10, 1.1)                        # reference: one row, no padding, no cache
        for name, (t, r, lp) in {"cache": (t_kv, r_kv, lp_kv), "no cache": (t_no, r_no, lp_no)}.items():
            assert t[i] == t_i[0] and r[i] == r_i[0], (arch, setting, name, i)
            assert torch.allclose(torch.tensor(lp[i]), torch.tensor(lp_i[0]), atol=1e-4), (arch, setting, name, i)


def test_absolute_position_model_needs_the_explicit_positions():
    """Guard for the test above: with positions switched off, the GPT-2 row of a padded batch differs from the
    row run alone - so the equality above is produced by the position handling, not by the model ignoring positions."""
    lm, builder = _lm("gpt2")
    torch.manual_seed(11)
    adapter = LinearAdapter(6, lm.hidden, n_tokens=1)
    z = torch.nn.functional.normalize(torch.randn(2, 6), dim=-1)
    lefts, rights = builder.batch(["cat", "aircraft carrier"], True)
    x, attn = lm.context(adapter(z), lefts, rights)
    cap, lens, _ = cs.tokenize_refs(lm.tok, ["A cat on the mat ."] * 2, builder.end_id, 16)
    x0, a0 = lm.context(adapter(z[:1]), lefts[:1], rights[:1])
    alone, _, _ = lm.nll(x0, a0, cap[:1], lens[:1])
    lm.explicit_positions = False
    nll, rows, _ = lm.nll(x, attn, cap, lens)
    assert not torch.allclose(nll[rows == 0], alone, atol=1e-4)


@pytest.mark.parametrize("arch", ["gpt2", "qwen2"])
def test_rows_that_end_early_do_not_disturb_the_rows_that_go_on(arch):
    lm, builder = _lm(arch)
    torch.manual_seed(7)
    adapter = LinearAdapter(6, lm.hidden, n_tokens=3)
    labels = ["cat", "aircraft carrier", "fire hydrant", "bench", "cat", "aircraft carrier", "bench", "fire hydrant"]
    z = torch.nn.functional.normalize(torch.randn(len(labels), 6), dim=-1)
    lefts, rights = builder.batch(labels, True)
    x, attn = lm.context(adapter(z), lefts, rights)
    # choose as end token one that these random weights emit at different steps in different rows
    lm.end_id = -1
    free, _, _ = lm.greedy(x, attn, 12, 1.1)
    first = lambda t: [row.index(t) if t in row else None for row in free]                # noqa: E731
    cands = [t for t in sorted({t for row in free for t in row}) if len(set(first(t))) > 1 and any(i is not None and i < 11 for i in first(t))]
    assert cands, "the toy model gave no token that appears at different steps"
    lm.end_id = cands[0]
    toks, reasons, logps = lm.greedy_cached(x, attn, 12, 1.1)
    n_tok = sorted(len(t) for t in toks)
    assert "end_token" in reasons and n_tok[0] < n_tok[-1], (reasons, n_tok)              # mixed: some rows stop before others
    for i in range(len(labels)):
        xi, ai = lm.context(adapter(z[i:i + 1]), lefts[i:i + 1], rights[i:i + 1])
        t_i, r_i, lp_i = lm.greedy(xi, ai, 12, 1.1)
        assert toks[i] == t_i[0] and reasons[i] == r_i[0], (arch, i)
        assert len(logps[i]) == len(toks[i]) + (reasons[i] == "end_token")               # the end token is scored, nothing after it
        assert torch.allclose(torch.tensor(logps[i]), torch.tensor(lp_i[0]), atol=1e-4)
