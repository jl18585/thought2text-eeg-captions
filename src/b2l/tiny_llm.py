"""A tiny randomly initialised causal LM with a chat template, built locally (no download).

Only for smoke tests of the caption pipeline: it exercises the real `transformers` interfaces
(inputs_embeds, attention masks, chat template, generation loop) in seconds on a CPU. Its captions are noise.
"""
from __future__ import annotations

import torch

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def build_tiny_llm(texts: list[str], hidden: int = 32, seed: int = 0):
    """-> (model, tokenizer). Vocabulary = the words of `texts` plus the chat tokens."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Sequence, Split, Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    specials = ["<|pad|>", "<|unk|>", "<|im_start|>", "<|im_end|>"]
    pre = Sequence([Split(r"<\|im_start\|>|<\|im_end\|>", behavior="isolated"), Whitespace()])
    words: dict[str, int] = {s: i for i, s in enumerate(specials)}
    probe = Tokenizer(WordLevel({"<|unk|>": 0}, unk_token="<|unk|>"))
    probe.pre_tokenizer = Whitespace()
    for t in list(texts) + ["system user assistant You are a helpful assistant . Describe the image in one sentence ."]:
        for w, _ in probe.pre_tokenizer.pre_tokenize_str(t):
            words.setdefault(w, len(words))
    tk = Tokenizer(WordLevel(words, unk_token="<|unk|>"))
    tk.pre_tokenizer = pre
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<|unk|>", pad_token="<|pad|>", eos_token="<|im_end|>",
                                  additional_special_tokens=["<|im_start|>"])
    tok.chat_template = CHATML
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=len(words), n_positions=256, n_embd=hidden, n_layer=2, n_head=2,
                     bos_token_id=words["<|im_start|>"], eos_token_id=words["<|im_end|>"])
    model = GPT2LMHeadModel(cfg)
    model.requires_grad_(False)
    return model.eval(), tok
