"""Answer-token supervision of ChannelNet by a frozen clean Stage-2 decoder."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import random

import torch
import torch.nn.functional as F

from .projector_lm import Thought2TextProjectorLM, build_training_example, load_frozen_llm

GROUPS = ("A", "B", "C", "D", "E", "F")


def derange_images(pairs, seed):
    """Map each eligible image to a different image of its own class."""
    groups = defaultdict(set)
    for label, image in pairs:
        groups[label].add(image)
    rng = random.Random(seed)
    mapping = {}
    for label in sorted(groups):
        images = sorted(groups[label])
        if len(images) >= 2:
            rng.shuffle(images)
            mapping.update(zip(images, images[1:] + images[:1]))
    return mapping


def shifted_answers(logits, labels):
    targets = labels[:, 1:]
    keep = targets.ne(-100)
    if not keep.any():
        raise ValueError("No caption/EOS tokens after causal shift")
    return logits[:, :-1][keep].float(), targets[keep]


def load_decoder(checkpoint, name, device, dtype="bfloat16", image_teacher=True):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if blob["protocol"] != "clean" or blob["llm"] != name:
        raise ValueError(f"Checkpoint protocol/backbone mismatch: {checkpoint}")
    if image_teacher and ("stage1_checkpoint" in blob or Path(checkpoint).parent.name != "stage2_shared"):
        raise ValueError("Expected image-only stage2_shared projector")
    llm, tok = load_frozen_llm(name, dtype, device)
    wrapper = Thought2TextProjectorLM(llm, tok, blob["embed_dim"], blob["n_soft_tokens"])
    wrapper.mm_proj.load_state_dict(blob["mm_proj"])
    wrapper.mm_proj.to(wrapper.llm_device)
    return wrapper.eval().requires_grad_(False)


class TokenObjective:
    """Evaluate decoder gradients in small chunks without changing ChannelNet batch statistics."""

    def __init__(self, cfg, proto, device, dataset):
        self.group = cfg["group"]
        self.text_cache = {}
        self.proto = proto
        self.name = cfg["llm"]
        self.temperature = float(cfg["temperature"])
        self.delta = float(cfg["delta"])
        self.microbatch = int(cfg["microbatch"])
        self.reg_weight = float(cfg["reg_weight"])
        self.token_weight = float(cfg["token_weight"])
        if proto["name"] != "clean" or not proto["loss"]["mask_prompt"] or self.group not in GROUPS:
            raise ValueError("Token experiments require clean answer-only supervision")
        if self.microbatch < 1 or not all(math.isfinite(x) and x > 0 for x in
                (self.delta, self.temperature, self.reg_weight, self.token_weight)):
            raise ValueError("Expected positive finite loss parameters and microbatch size")
        self.decoder = None
        if self.group in "CDEF":
            self.decoder = load_decoder(cfg["teacher"], self.name, device, cfg["dtype"])
        self.clip = dataset.clip_embeddings
        self.wrong = {}
        if self.group == "F":
            pairs = [(int(dataset.raw.records[i]["label"]), int(dataset.raw.records[i]["image"]))
                     for i in dataset.indices]
            self.wrong = derange_images(pairs, cfg["pair_seed"])
            if len(self.wrong) != len(set(image for _, image in pairs)):
                raise ValueError("F requires a distinct training image per class; match D/F eligibility first")

    def example(self, label, caption):
        key = (label, caption)
        if key not in self.text_cache:
            self.text_cache[key] = build_training_example(self.decoder.tok, label, caption, self.proto, self.name)
        return self.text_cache[key]

    def decoder_sum(self, z, v, examples):
        # The same answer prefix and the same labels are used for both paths.
        if self.group != "E":
            with torch.no_grad():
                teacher, _ = self.decoder.answer_logits(v, examples)
                log_p = F.log_softmax(teacher / self.temperature, dim=-1)
        student, targets = self.decoder.answer_logits(z, examples)
        if self.group == "E":
            return F.cross_entropy(student, targets, reduction="sum"), targets.numel()
        log_q = F.log_softmax(student / self.temperature, dim=-1)
        return (self.temperature ** 2 * F.kl_div(log_q, log_p, log_target=True, reduction="sum"),
                targets.numel())

    def alignment(self, z, v, batch):
        if self.group == "A":
            return self.reg_weight * F.mse_loss(z, v)
        reg = self.reg_weight * F.huber_loss(z, v, delta=self.delta) if self.group != "C" else z.new_zeros(())
        if self.group == "B":
            return reg
        if self.group == "F":
            v = self.clip[[self.wrong[int(i)] for i in batch["image_id"]]].to(z.device)
        examples = [self.example(l, c) for l, c in zip(batch["label_string"], batch["caption"])]
        # Accumulate exact d(sum token losses)/dz, then backpropagate once through the
        # full-batch ChannelNet graph. No decoder activation survives a chunk.
        dz = torch.empty_like(z)
        value = z.new_zeros((), dtype=torch.float32)
        count = 0
        for start in range(0, len(examples), self.microbatch):
            region = slice(start, start + self.microbatch)
            leaf = z[region].detach().requires_grad_(True)
            summed, n = self.decoder_sum(leaf, v[region], examples[region])
            dz[region] = torch.autograd.grad(summed, leaf)[0]
            value += summed.detach()
            count += n
        token_mean = (value + ((z - z.detach()) * dz).sum()) / count
        return reg + self.token_weight * token_mean
