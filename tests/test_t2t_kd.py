"""Regression checks for the frozen decoder objective and controlled experiment."""
import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from b2l.t2t import token_kd
from b2l.t2t.channelnet import ChannelNetEncoder
from b2l.t2t.kd_controls import generate_controls
from b2l.t2t.kd_score import interval
from b2l.t2t.projector_lm import Thought2TextProjectorLM
from b2l.t2t.protocol import resolve_protocol
from b2l.t2t.train_stage1 import run_t2t_stage1
from b2l.t2t.train_stage23 import run_t2t_stage23

spec = importlib.util.spec_from_file_location("t2t_smoke", ROOT / "scripts/t2t_smoke_test.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def decoder():
    tok = smoke._MiniTokenizer(["cat", "dog", "sits", "on", "grass", "A"])
    tok.convert_ids_to_tokens = lambda ids: [tok.id2tok[i] for i in ids]
    llm = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok.vocab), n_embd=16,
        n_head=2, n_layer=1, n_positions=160, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    return Thought2TextProjectorLM(llm, tok, 32).requires_grad_(False).eval()


@pytest.mark.parametrize("group", ["C", "D", "E"])
def test_chunked_gradient_matches_full_decoder(monkeypatch, group):
    torch.manual_seed(17)
    wrapper = decoder()
    monkeypatch.setattr(token_kd, "load_decoder", lambda *args: wrapper)
    cfg = dict(group=group, llm="tiny", temperature=2., delta=.5, microbatch=1,
               reg_weight=.5, token_weight=1., teacher="tiny", dtype="float32")
    obj = token_kd.TokenObjective(cfg, resolve_protocol({"protocol":"clean"}), "cpu", SimpleNamespace(clip_embeddings=None))
    z = torch.randn(2,32,requires_grad=True)
    v = torch.randn_like(z)
    batch = {"label_string":["cat","dog"],"caption":["cat sits","dog sits on grass"]}
    examples = [obj.example(l,c) for l,c in zip(batch["label_string"],batch["caption"])]
    logits, targets = wrapper.answer_logits(z, examples)
    want = torch.tensor([wrapper.tok.vocab[t] for t in ["cat","sits","<|im_end|>","dog","sits","on","grass","<|im_end|>"]])
    torch.testing.assert_close(targets,want)
    if group == "E":
        expected = F.cross_entropy(logits,targets)
    else:
        teacher = wrapper.answer_logits(v, examples)[0]
        expected = 4 * F.kl_div((logits/2).log_softmax(-1), (teacher/2).softmax(-1), reduction="batchmean")
    if group != "C":
        expected = expected + .5*F.huber_loss(z,v,delta=.5)
    grad = torch.autograd.grad(expected,z)[0]
    actual = obj.alignment(z,v,batch)
    actual.backward()
    torch.testing.assert_close(actual, expected, atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(z.grad,grad,atol=2e-6,rtol=1e-4)
    assert z.grad.norm() > 0 and all(p.grad is None for p in wrapper.parameters())
    if group == "C":
        assert abs(obj.alignment(z,z.detach(),batch).item()) < 2e-6


def test_image_pairing_bootstrap():
    pairs = [(0,1),(0,1),(0,2),(1,3),(2,4),(2,5),(2,6)]
    mapping = token_kd.derange_images(pairs,42)
    assert set(mapping) == set(mapping.values()) == {1,2,4,5,6}
    assert all(i!=j and (i<3)==(j<3) for i,j in mapping.items())
    assert mapping == token_kd.derange_images(list(reversed(pairs)),42)
    assert interval([0,0,0],42)["ci95"] == [0,0]


def test_clean_pipeline_smoke(tmp_path, monkeypatch):
    torch.manual_seed(42)
    block, images, clip, classes = smoke._make_synthetic_cvpr2017(tmp_path, n_imgs_per_cls=6)
    # Deduplicated 2 train, 2 validation and 2 test images per class.
    split = {key: [] for key in ("train","val","test")}
    for i in range(24):
        split[("train","val","test")[(i%6)//2]].extend([2*i,2*i+1])
    sp = block/"kd_split.pt"
    torch.save({"splits":[split]}, sp)
    raw = torch.load(block/"eeg_55_95_std.pth", weights_only=False)
    cache = tmp_path/"clip.pt"
    torch.save(dict(clip_model="tiny-clip",image_variant="sketch",image_names=raw["images"],embeddings=clip),cache)
    data = dict(eeg_dataset=str(block/"eeg_55_95_std.pth"), splits_all_path=str(sp), split_num=0,
        len_min=450,len_max=600,subject=0,time_low=20,time_high=460,image_dir=str(images),
        clip_cache_path=str(cache),clip_model="tiny-clip",image_variant="sketch")
    cfg = dict(protocol="clean",experiment=dict(output_root=str(tmp_path),name="baseline",seed=42,tag="teacher"),
        model=dict(in_channels=1,temp_channels=2,out_channels=4,num_classes=len(classes),embedding_size=32,
            input_width=440,input_height=16,num_temp_layers=2,num_spatial_layers=2,num_residual_blocks=1),
        data=data,train=dict(device="cpu",batch_size=4,epochs=1,epochs_eeg=1,epochs_image=1),
        llm=dict(name="tiny",device="cpu",dtype="float32"),decoding=dict(max_new_tokens=2))
    wrapper = decoder()
    pair = (wrapper.llm,wrapper.tok)
    monkeypatch.setattr(token_kd,"load_frozen_llm",lambda *a,**kw: pair)
    baseline = run_t2t_stage1(cfg,clip)["checkpoint_best"]
    cfg["stage1"]={"checkpoint":baseline}
    teacher = run_t2t_stage23(cfg,llm_and_tok=pair,clip_embeddings=clip,stage2_only=True)
    obj = dict(group="D",llm="tiny",teacher=teacher["checkpoint"],dtype="float32",temperature=1,
               delta=.5,microbatch=1,reg_weight=.5,token_weight=.5,pair_seed=2023)
    for group in ["B","C","D","E","F"]:
        cfg["experiment"]["name"]=group
        cfg["train"]["token_objective"]=dict(obj,group=group)
        summary = run_t2t_stage1(cfg,clip,resume=True)
        assert summary["test"]["n"]==16
        if group=="D":
            student=summary["checkpoint_best"]
    cfg["experiment"]["tag"]="arm_D"
    cfg["stage1"]["checkpoint"]=student
    cfg["train"].update(shared_image_projector=teacher["checkpoint"],shared_image_projector_sha256=teacher["sha256"])
    run_t2t_stage23(cfg,llm_and_tok=pair,clip_embeddings=clip)
    for action in ("probe","controls"):
        generate_controls(cfg,teacher["checkpoint"],baseline,action,"val",2023,2)
    files = list((tmp_path/"results/t2t/arm_D").rglob("*.jsonl"))
    assert len(files)==3
    import json
    for path in files:
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        assert len(rows)==2 and all(r["donor_id"]!=r["image_id"] for r in rows)
