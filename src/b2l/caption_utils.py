"""Torch-free text helpers for reference captions (stage 3) and the adapter prompt (stage 6)."""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9]+")
_META_RE = re.compile(r"\b(photo|photograph|image|picture|main object)\b")

# One fixed instruction for every route, at training and at inference.
INSTRUCTION = "Describe the image in one sentence."

# What the captioning model is asked. The object name is given (it is the dataset's own label), so the
# reference caption names a verifiable object; attributes must come from the picture.
CAPTION_PROMPT = (
    'This photo shows: {name}. Write a caption for it in the style of an image-captioning dataset: one short '
    'sentence of 8 to 15 words that begins with "A", "An", "Two", "Several" or "Some", for example '
    '"A brown dog lying on a green couch." The caption must contain the word "{name}" and one or two attributes '
    'that are clearly visible (color, material, shape, or surroundings). Do not use the words "photo" or '
    '"image" and do not read out text or numbers. Output only the caption.'
)


def clean_concept(concept: str) -> str:
    """THINGS concept id -> readable noun: 'air_conditioner' -> 'air conditioner', 'bat2' -> 'bat'."""
    return re.sub(r"\d+$", "", concept).replace("_", " ").strip()


def with_article(noun: str) -> str:
    low = noun.lower()
    if low.endswith("s") and not low.endswith(("ss", "us", "is")):      # jeans, glasses, chips: plural
        return noun
    return ("an " if low[:1] in "aeiou" else "a ") + noun


# Short style: only the main things in the picture and how they relate — no lists of colors or details.
CAPTION_PROMPT_SIMPLE = (
    'This photo shows: {name}. Write a very short caption of 4 to 9 words. Name the {name} and say how it relates '
    'to the one or two other main things in the picture: where it is, who is holding or using it, or what it is '
    'doing. Examples: "Several alpacas standing in the grassland." "A glass ashtray on the table." '
    '"A man holding a baseball bat." "Two boats on a lake." Start with an article or a number word like the '
    'examples, and write a single clause without commas. Use at most one adjective, and only if it is the '
    'material, the number or the single most obvious property. Do not list colors or details, do not use the '
    'words "photo", "image" or "background", and do not write brand names, letters or numbers that appear in the '
    'picture. The caption must contain the word "{name}". Output only the caption.'
)

# Second try for pictures whose first short caption came out long or with a comma.
CAPTION_PROMPT_SIMPLE_RETRY = (
    'This photo shows: {name}. Write a caption of 5 to 7 words in the same form as these examples: "Several '
    'alpacas standing in the grassland." "A glass ashtray on the table." "A man holding a baseball bat." '
    '"Two boats on a lake." Start with an article or a number word, name the {name}, and mention only one other '
    'thing: where the {name} is or what it is doing. No commas, no colors, no details, no brand names or letters. '
    'The caption must contain the word "{name}". Output only the caption.'
)

CAPTION_PROMPTS = {"detailed": CAPTION_PROMPT, "simple": CAPTION_PROMPT_SIMPLE, "simple_retry": CAPTION_PROMPT_SIMPLE_RETRY}


def needs_shorter(caption: str, max_words: int) -> bool:
    """A short-style caption that should be asked for again: more than `max_words` words, or a comma."""
    return len(str(caption).split()) > max_words or "," in str(caption)


def pick_shorter(first: str, second: str) -> str:
    """Keep the second attempt only if it is a usable sentence and shorter than the first."""
    n1, n2 = len(str(first).split()), len(str(second).split())
    return second if 3 <= n2 < n1 else first


def caption_prompt(concept: str, style: str = "detailed") -> str:
    if style not in CAPTION_PROMPTS:
        raise ValueError(f"unknown caption style {style!r}; choose from {sorted(CAPTION_PROMPTS)}")
    return CAPTION_PROMPTS[style].format(name=clean_concept(concept))


def template_caption(concept: str) -> str:
    """Fallback reference caption that needs no captioning model (object only, no attributes)."""
    return f"A photo of {with_article(clean_concept(concept))}."


def postprocess_caption(text: str) -> str:
    """First non-empty line, no surrounding quotes, single spaces, terminal punctuation."""
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines:
        return ""
    s = re.sub(r"\s+", " ", lines[0]).strip().strip("\"'“”‘’ ").strip()
    if s and s[-1] not in ".!?":
        s += "."
    return s


_A_BEFORE_VOWEL_LETTER = ("unif", "unic", "uniq", "unit", "univ", "unis", "use", "usu", "ute", "uku", "ufo",
                          "eu", "ewe", "one", "once")                                            # "a uniform"
_AN_BEFORE_CONSONANT_LETTER = ("hour", "honest", "honor", "heir")                                # "an hour"


def fix_leading_article(caption: str) -> str:
    """Correct a leading "A"/"An" that does not match the next word ("An fluffy cloud" -> "A fluffy cloud").

    Only the first word is touched; all-caps next words (acronyms such as "MRI") are left alone.
    """
    m = re.match(r"^(An?)\s+(\S+)", caption)
    if not m:
        return caption
    art, nxt = m.group(1), m.group(2)
    if nxt.isupper() and len(nxt) > 1:
        return caption
    low = nxt.lower()
    if low[:1] in "aeiou":
        want = "A" if low.startswith(_A_BEFORE_VOWEL_LETTER) else "An"
    elif low[:1].isalpha():
        want = "An" if low.startswith(_AN_BEFORE_CONSONANT_LETTER) else "A"
    else:
        return caption
    return caption if art == want else want + caption[len(art):]


def _same_word(a: str, b: str) -> bool:
    """Equal up to a plural ending: bat/bats, box/boxes, cherry/cherries, leaf/leaves."""
    if a == b:
        return True
    for x, y in ((a, b), (b, a)):
        if y in (x + "s", x + "es"):
            return True
        if x.endswith("y") and y == x[:-1] + "ies":
            return True
        if x.endswith("f") and y == x[:-1] + "ves":
            return True
        if x.endswith("fe") and y == x[:-2] + "ves":
            return True
    return False


def mentions_concept(caption: str, concept: str) -> bool:
    """Does the caption name the object? Whole words only ("leg" is not found in "elegant"), plural tolerant.

    Every word of the object name must occur as a word of the caption; a name written as one word in one place
    and two in the other ("doorknob" / "door knob") also counts.
    """
    cap = _WORD_RE.findall(str(caption).lower())
    name = _WORD_RE.findall(clean_concept(concept).lower())
    if not cap or not name:
        return False
    if all(any(_same_word(n, w) for w in cap) for n in name):
        return True
    joined = "".join(name)
    cands = cap + [a + b for a, b in zip(cap, cap[1:])]
    return any(_same_word(joined, w) for w in cands)


def split_at_placeholder(rendered: str, placeholder: str) -> tuple[str, str]:
    """Split a rendered prompt into the text before and after the single EEG placeholder."""
    if rendered.count(placeholder) != 1:
        raise ValueError(f"expected exactly one placeholder in the rendered prompt, found {rendered.count(placeholder)}")
    pre, post = rendered.split(placeholder)
    return pre, post



def words(text: str) -> list[str]:
    return _WORD_RE.findall(str(text).lower())


def unigram_f1(candidate: str, reference: str) -> float:
    """Bag-of-words F1 between a generated and a reference caption (clipped counts). 0..1."""
    from collections import Counter

    c, r = Counter(words(candidate)), Counter(words(reference))
    overlap = sum((c & r).values())
    if overlap == 0:
        return 0.0
    p, q = overlap / sum(c.values()), overlap / sum(r.values())
    return 2 * p * q / (p + q)


def concept_derangement(concepts: list[str], seed: int = 0, tries: int = 200):
    """Permutation `perm` with concepts[perm[i]] != concepts[i] wherever that is possible.

    Used for the shuffled-EEG control: sample i receives the EEG vector of another sample that shows a
    different object. Returns (perm, n_same_concept) — n_same_concept is 0 unless one concept holds more than
    half of the samples.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    c = np.asarray(concepts)
    n = len(c)
    best, best_bad = None, n + 1
    for _ in range(tries):
        perm = rng.permutation(n)
        bad = np.flatnonzero(c[perm] == c)
        for i in bad:                                   # repair: swap with a position that fixes both
            for j in rng.permutation(n):
                if c[perm[j]] != c[i] and c[perm[i]] != c[j]:
                    perm[i], perm[j] = perm[j], perm[i]
                    break
        n_bad = int((c[perm] == c).sum())
        if n_bad < best_bad:
            best, best_bad = perm, n_bad
        if n_bad == 0:
            break
    return best, best_bad


def caption_stats(captions: list[str], concepts: list[str] | None = None) -> dict:
    """Length / diversity / object-mention summary of a list of captions."""
    n = len(captions)
    lens = [len(words(c)) for c in captions]
    out = {
        "n": n,
        "n_empty": sum(1 for c in captions if not c.strip()),
        "n_distinct": len(set(captions)),
        "distinct_ratio": len(set(captions)) / n if n else 0.0,
        "words_mean": sum(lens) / n if n else 0.0,
        "words_min": min(lens) if lens else 0,
        "words_max": max(lens) if lens else 0,
    }
    out["n_meta_words"] = sum(1 for c in captions if _META_RE.search(c.lower()))     # "photo", "image", ...
    if concepts is not None:
        out["object_rate"] = sum(mentions_concept(c, k) for c, k in zip(captions, concepts)) / n if n else 0.0
    return out
