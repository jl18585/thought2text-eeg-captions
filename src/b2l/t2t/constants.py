"""Constants and diagnostic text helpers for the CVPR2017 / Thought2Text benchmark."""
from __future__ import annotations

import re
from typing import Iterable

# Exact 40-class ImageNet synset -> human-readable object string from Thought2Text `constants.py`.
LABEL_MAP: dict[str, str] = {
    "n02106662": "dog",
    "n02124075": "cat",
    "n02281787": "butterfly",
    "n02389026": "horse",
    "n02492035": "monkey",
    "n02504458": "elephant",
    "n02510455": "panda or pandas",
    "n02607072": "clownfish or fish",
    "n02690373": "airplane",
    "n02906734": "brush",
    "n02951358": "canoe or boat",
    "n02992529": "cell phone",
    "n03063599": "coffee mug",
    "n03100240": "car",
    "n03180011": "computer",
    "n03197337": "watch or watches",
    "n03272010": "guitar",
    "n03272562": "train",
    "n03297495": "coffee maker",
    "n03376595": "chair",
    "n03445777": "ball",
    "n03452741": "piano",
    "n03584829": "ironing machine",
    "n03590841": "pumpkin",
    "n03709823": "handbag",
    "n03773504": "rocket",
    "n03775071": "gloves",
    "n03792782": "bicycle",
    "n03792972": "camp or camping",
    "n03877472": "girl",
    "n03888257": "parachutes",
    "n03982430": "pool table",
    "n04044716": "tower",
    "n04069434": "camera",
    "n04086273": "gun",
    "n04120489": "shoes",
    "n07753592": "fruits and vegetables",
    "n07873807": "pizza",
    "n11939491": "flower",
    "n13054560": "mushroom",
}

# Exact integer class-id -> object string mapping from Thought2Text `constants.py`.
AUTHOR_ID2LABEL: dict[int, str] = {
    0: "horse",
    1: "parachutes",
    2: "ironing machine",
    3: "clownfish or fish",
    4: "coffee maker",
    5: "coffee mug",
    6: "bicycle",
    7: "gun",
    8: "panda or pandas",
    9: "flower",
    10: "canoe or boat",
    11: "butterfly",
    12: "dog",
    13: "shoes",
    14: "pumpkin",
    15: "cell phone",
    16: "ball",
    17: "computer",
    18: "brush",
    19: "pizza",
    20: "rocket",
    21: "monkey",
    22: "pool table",
    23: "handbag",
    24: "car",
    25: "chair",
    26: "girl",
    27: "gloves",
    28: "guitar",
    29: "camera",
    30: "piano",
    31: "camp or camping",
    32: "fruits and vegetables",
    33: "mushroom",
    34: "watch or watches",
    35: "elephant",
    36: "airplane",
    37: "train",
    38: "tower",
    39: "cat",
}

VARIANT_NAMES: tuple[str, ...] = (
    "ALL",
    "NO_STAGE2",
    "ONLY_EEG",
    "ONLY_OBJ",
    "OBJ+RAND_EMB",
)

REFUSAL_PHRASES: tuple[str, ...] = (
    "i'm sorry",
    "i am sorry",
    "i cannot",
    "i can't",
    "don't have access",
    "do not have access",
    "haven't provided",
    "have not provided",
    "unable to see",
    "no image",
    "please provide the image",
    "please attach",
    "as a text-based ai",
)


def synset_to_label(synset: str) -> str:
    """Resolve ImageNet synset ID (or image filename prefix) to the Thought2Text label string."""
    key = synset.split("_")[0]
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    return key


def build_id2label(dataset_items: Iterable[dict], images: list[str]) -> dict[int, str]:
    """Derive {int(label_id): label_string} directly from loaded CVPR2017 records.

    Raises ValueError if the same integer label maps to two different synset label strings.
    """
    mapping: dict[int, str] = {}
    for item in dataset_items:
        lid = int(item["label"])
        img_name = images[int(item["image"])]
        lstr = synset_to_label(img_name)
        if lid in mapping and mapping[lid] != lstr:
            raise ValueError(f"Inconsistent label id {lid}: {mapping[lid]!r} vs {lstr!r}")
        mapping[lid] = lstr
    return dict(sorted(mapping.items()))


def _label_terms(label_string: str) -> list[str]:
    """Expand compound Thought2Text label strings ('canoe or boat', 'fruits and vegetables') into terms."""
    parts = re.split(r"\s+(?:or|and)\s+", label_string.strip().lower())
    out = [p.strip() for p in parts if p.strip()]
    return out or [label_string.strip().lower()]


def mentions_object(caption: str | None, label_string: str) -> bool:
    """Whole-word (plural-tolerant) check whether `caption` mentions any term of `label_string`."""
    if not caption:
        return False
    text = str(caption).lower()
    for term in _label_terms(label_string):
        base = term[:-1] if term.endswith("s") and len(term) > 3 and not term.endswith("ss") else term
        pat = rf"\b(?:{re.escape(term)}|{re.escape(base)}(?:e?s)?)\b"
        if re.search(pat, text):
            return True
    return False


def is_refusal(caption: str | None) -> bool:
    if not caption:
        return False
    low = str(caption).lower()
    return any(p in low for p in REFUSAL_PHRASES)


def has_prompt_leak(caption: str | None) -> bool:
    if not caption:
        return False
    low = str(caption).lower()
    return "describe this image in one sentence" in low or "<image>" in low
