import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.models import LinearAdapter, adapter_from_checkpoint  # noqa: E402
from b2l.train_adapter import CaptionLM, eval_loss  # noqa: E402

V = 12


class _FakeLLM(torch.nn.Module):
    """One-hot embeddings; at every position it predicts (input token + 1) % V with high confidence.
    A soft prompt is read as the token with the largest coordinate."""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(V, V)
        with torch.no_grad():
            self.emb.weight.copy_(torch.eye(V))
        self.seen = None

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds, attention_mask, use_cache=False):
        self.seen = (inputs_embeds.detach().clone(), attention_mask.clone())
        return SimpleNamespace(logits=30.0 * torch.roll(inputs_embeds, shifts=1, dims=-1))


def _lm(pre_ids, post_ids, end_id=0):
    tok = SimpleNamespace(pad_token_id=None)
    return CaptionLM(_FakeLLM(), tok, {"pre_ids": pre_ids, "post_ids": post_ids, "end_id": end_id}, torch.device("cpu"))


def test_adapter_is_one_linear_layer_and_norm_matching():
    torch.manual_seed(0)
    a = LinearAdapter(768, 64)
    assert [n for n, _ in a.named_parameters()] == ["proj.weight", "proj.bias"]
    z = torch.nn.functional.normalize(torch.randn(100, 768), dim=-1)
    a.match_norm(z, 0.5)
    assert float(a(z).norm(dim=-1).mean()) == pytest.approx(0.5, rel=1e-4)
    assert float(a.proj.bias.abs().sum()) == 0.0


def test_sequence_layout_shift_and_padding_mask():
    lm = _lm(pre_ids=[9, 10], post_ids=[3, 4])
    cap = torch.tensor([[5, 6, 7, 0], [5, 0, 0, 0]])          # second caption: token 5, then the end token 0, then padding
    lens = torch.tensor([3, 2])
    soft = torch.zeros(2, V)
    soft[:, 11] = 1.0                                           # soft prompt "looks like" token 11
    nll, rows, correct = lm.nll(soft, cap, lens)
    x, attn = lm.llm.seen
    # layout: [pre][soft][post][caption]
    assert x.shape == (2, 2 + 1 + 2 + 3, V)
    assert x[0].argmax(-1).tolist() == [9, 10, 11, 3, 4, 5, 6, 7]
    assert attn.tolist() == [[1] * 8, [1] * 7 + [0]]
    # 3 + 2 caption tokens are scored, nothing else; the first is predicted from the last prompt token (4 -> 5)
    assert nll.shape == (5,) and rows.tolist() == [0, 0, 0, 1, 1]
    assert correct.tolist() == [True, True, True, True, False]          # fake LLM says 5 -> 6, the reference says end (0)
    assert float(nll[:4].max()) < 1e-3 and float(nll[4]) > 10


def test_no_soft_prompt_and_eval_loss():
    lm = _lm(pre_ids=[], post_ids=[4])
    cap = torch.tensor([[5, 6], [5, 6], [5, 9]])
    lens = torch.tensor([2, 2, 2])
    nll, rows, correct = lm.nll(None, cap, lens)
    assert lm.llm.seen[0].shape[1] == 1 + 2 and correct.tolist() == [True, True, True, True, True, False]
    adapter = LinearAdapter(4, V)
    res, per = eval_loss(lm, adapter, torch.randn(3, 4), cap, lens, batch_size=2)
    assert per.shape == (3,) and res["tok_acc"] == pytest.approx(5 / 6)
    assert float(per[2]) > float(per[0]) and res["loss"] == pytest.approx(float(per.sum()) / 6)


def test_gradient_reaches_only_the_adapter():
    lm = _lm(pre_ids=[9], post_ids=[4])
    lm.llm.requires_grad_(False)
    adapter = LinearAdapter(4, V)
    cap, lens = torch.tensor([[5, 6, 0]]), torch.tensor([3])
    nll, _, _ = lm.nll(adapter(torch.randn(1, 4)), cap, lens)
    nll.mean().backward()
    assert adapter.proj.weight.grad is not None
    assert all(p.grad is None for p in lm.llm.parameters())


def test_generation_loop_stops_at_end_token_or_length_limit():
    # fake LLM: next token = last token + 1. Row 0 starts from "token 4", row 1 from "token 6"; end token is 8.
    lm = _lm(pre_ids=[9], post_ids=[], end_id=8)
    soft = torch.zeros(2, V)
    soft[0, 4] = 1.0
    soft[1, 6] = 1.0
    tokens, reasons, logps = lm.greedy_decode(soft, max_new_tokens=10)
    assert tokens == [[5, 6, 7], [7]] and reasons == ["end_token", "end_token"]
    assert [len(x) for x in logps] == [4, 2]                      # every generated token plus the end token
    x, attn = lm.llm.seen                                          # last call: only row 0 was still running
    assert x[0].argmax(-1).tolist() == [9, 4, 5, 6, 7]             # new tokens were appended to the context
    assert attn.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]     # the finished row only got masked padding
    tokens, reasons, logps = lm.greedy_decode(soft, max_new_tokens=2)
    assert tokens == [[5, 6], [7]] and reasons == ["length_limit", "end_token"]
    tokens, reasons, _ = lm.greedy_decode(soft[:1], max_new_tokens=1)
    assert tokens == [[5]] and reasons == ["length_limit"]


def test_adapter_with_several_soft_prompt_vectors():
    torch.manual_seed(0)
    a = LinearAdapter(768, 64, n_tokens=4)
    assert [n for n, _ in a.named_parameters()] == ["proj.weight", "proj.bias"] and a.proj.out_features == 4 * 64
    z = torch.nn.functional.normalize(torch.randn(50, 768), dim=-1)
    a.match_norm(z, 0.5)
    out = a(z)
    assert out.shape == (50, 4, 64) and float(out.norm(dim=-1).mean()) == pytest.approx(0.5, rel=1e-4)
    b = adapter_from_checkpoint({"in_dim": 768, "out_dim": 64, "n_tokens": 4, "adapter": a.state_dict()})
    assert torch.equal(b(z), out)
    old = LinearAdapter(768, 64)                                   # checkpoints written before n_tokens existed
    assert adapter_from_checkpoint({"in_dim": 768, "out_dim": 64, "adapter": old.state_dict()})(z).shape == (50, 64)


def test_sequence_with_two_soft_prompt_positions():
    lm = _lm([1, 2], [3])
    soft = torch.zeros(2, 2, V)
    soft[:, 0, 5] = 1.0
    soft[:, 1, 6] = 1.0
    cap = torch.tensor([[4, 5, 0], [4, 0, 0]])
    nll, rows, corr = lm.nll(soft, cap, torch.tensor([3, 2]))
    x, attn = lm.llm.seen
    assert x.shape[1] == 2 + 2 + 1 + 3                             # prompt before, 2 soft positions, prompt after, caption
    assert int(x[0, 2].argmax()) == 5 and int(x[0, 3].argmax()) == 6 and int(x[0, 4].argmax()) == 3
    assert nll.shape[0] == 5 and rows.tolist() == [0, 0, 0, 1, 1]
    toks, reasons, _ = lm.greedy_decode(soft, 4)
    assert len(toks) == 2 and set(reasons) <= {"end_token", "length_limit"}


def test_interface_diagnosis_helpers():
    from b2l.diagnose_interface import knn_average, rescale_around

    pool = torch.nn.functional.normalize(torch.tensor([[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0], [0, 0, 1.0]]), dim=-1)
    z = torch.nn.functional.normalize(torch.tensor([[1.0, 0.05, 0], [0, 0.1, 1.0]]), dim=-1)
    avg, idx = knn_average(z, pool, 2)
    assert idx.tolist() == [[0, 1], [3, 2]] and torch.allclose(avg[0], (pool[0] + pool[1]) / 2)
    ex = torch.zeros(2, 4, dtype=torch.bool)
    ex[0, 0] = True                                              # query 0 may not use pool row 0
    assert knn_average(z, pool, 1, ex)[1].tolist() == [[1], [3]]
    mu = torch.tensor([[0.5, 0.5, 0.0]])
    v = rescale_around(pool[:1], mu, 0.3)
    assert float(v.norm()) == pytest.approx(1.0, abs=1e-6)
    d = mu + 0.3 * torch.nn.functional.normalize(pool[:1] - mu, dim=-1)
    assert torch.allclose(v, torch.nn.functional.normalize(d, dim=-1))


def test_dual_eeg_model_and_mapping_loss():
    from b2l.losses import mapping_loss
    from b2l.models import EEGAligner

    torch.manual_seed(0)
    m = {"n_channels": 63, "n_times": 250, "emb_size": 40, "dropout": 0.5, "proj_dim": 768, "drop_proj": 0.5}
    plain = EEGAligner.from_config(m)
    assert plain.map_head is None and not any(k.startswith(("map_head", "pic_")) for k in plain.state_dict())
    dual = EEGAligner.from_config({**m, "map_head": {"input": "features", "hidden": 64, "dropout": 0.0}}).eval()
    mu = torch.nn.functional.normalize(torch.randn(1, 768), dim=-1) * 0.7
    dual.set_picture_geometry(mu, 0.6)
    x = torch.randn(3, 1, 63, 250)
    z, r_hat = dual.embed_both(x)
    assert z.shape == (3, 768) and r_hat.shape == (3, 768) and torch.allclose(z, dual.embed(x), atol=1e-6)
    v = dual.to_picture_space(r_hat, 1.0)
    assert torch.allclose(v.norm(dim=-1), torch.ones(3), atol=1e-5)
    before = mu + 0.6 * torch.nn.functional.normalize(r_hat, dim=-1)           # exactly 0.6 away from the mean
    assert torch.allclose((before - mu).norm(dim=-1), torch.full((3,), 0.6), atol=1e-5)
    assert torch.allclose(dual.to_picture_space(r_hat, None), torch.nn.functional.normalize(mu + r_hat, dim=-1))
    # the stored geometry travels with the checkpoint
    again = EEGAligner.from_config({**m, "map_head": {"input": "features", "hidden": 64, "dropout": 0.0}}).eval()
    again.load_state_dict(dual.state_dict())
    assert torch.allclose(again.embed_mapped(x), dual.embed_mapped(x), atol=1e-6)

    r = torch.randn(5, 768) * 0.02
    zero, parts0 = mapping_loss(torch.zeros_like(r), r, float(r.norm(dim=-1).mean()), "mse")
    assert 0.9 < float(zero) < 1.2                                # "always the mean" scores about 1
    perfect, parts1 = mapping_loss(r.clone(), r, 1.0, "mse_cos")
    assert float(perfect) < 1e-5 and parts1["map_cos"] == pytest.approx(1.0, abs=1e-5)
    flipped, _ = mapping_loss(-r, r, 1.0, "cos")
    assert float(flipped) == pytest.approx(2.0, abs=1e-5)
