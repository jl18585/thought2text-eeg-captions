"""Thought2Text (Mishra et al., NAACL Findings 2025) reproduction package.

Self-contained implementation supporting both:
- `protocol="author"`: faithful reproduction of `abhijitmishra/Thought2Text`
  (including Stage-3 classifier filtering, full-sequence CE loss, author token slicing,
  and per-script decoding settings).
- `protocol="clean"`: controlled comparison with verified bugs fixed (no EOS/PAD
  truncation of `<label_string>`, caption-only loss masking, clean `ONLY_OBJ` prompt
  handling, matched-norm random embeddings, and unified greedy decoding).
"""
from __future__ import annotations

from .channelnet import ChannelNetConfig, ChannelNetEncoder
from .constants import AUTHOR_ID2LABEL, LABEL_MAP, VARIANT_NAMES

__all__ = [
    "AUTHOR_ID2LABEL",
    "LABEL_MAP",
    "VARIANT_NAMES",
    "ChannelNetConfig",
    "ChannelNetEncoder",
]
