"""Small Hugging Face loading helpers that work across transformers versions."""
from __future__ import annotations

import torch


def torch_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def from_pretrained_dtype(cls, name: str, dtype: torch.dtype, **kw):
    """`dtype=` is the current argument name; older releases call it `torch_dtype=`."""
    try:
        return cls.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:
        return cls.from_pretrained(name, torch_dtype=dtype, **kw)


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
