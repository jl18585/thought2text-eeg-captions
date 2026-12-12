"""M5 label path: where an object label in the prompt comes from, and the guard that keeps true labels out.

Thought2Text puts an object label next to the EEG embedding in the prompt
("<image> <label_string> Describe this image in one sentence:"). In its code the label is the ground truth
during training and the output of the stage-1 EEG classifier at inference (inference.py, commit 475eb89).

THINGS-EEG2 test concepts are unseen during training, so a closed-set classifier cannot name them. This port
replaces the classifier by retrieval over a declared candidate gallery:

    EEG vector -> similarity to every candidate picture -> best candidate -> that picture's concept name

Everything in this file is torch-free except `predict_labels`, which accepts numpy arrays or tensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .caption_utils import clean_concept

GROUND_TRUTH = "ground_truth"
EEG_RETRIEVAL = "eeg_retrieval"
LABEL_SOURCES = (GROUND_TRUTH, EEG_RETRIEVAL)


class LabelLeakError(RuntimeError):
    """A ground-truth label was about to enter an evaluated EEG inference path."""


@dataclass
class LabelSet:
    """Labels for a list of samples together with where they came from.

    labels:   the text that goes into the prompt (cleaned concept names)
    source:   GROUND_TRUTH or EEG_RETRIEVAL
    gallery:  description of the candidate set used for retrieval (None for ground truth)
    index:    for retrieval, the candidate chosen for every sample
    """
    labels: list[str]
    source: str
    gallery: str | None = None
    index: list[int] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.source not in LABEL_SOURCES:
            raise ValueError(f"label source must be one of {LABEL_SOURCES}, got {self.source!r}")
        if self.source == EEG_RETRIEVAL and not self.gallery:
            raise ValueError("labels from retrieval must name their candidate gallery")

    def __len__(self) -> int:
        return len(self.labels)

    def take(self, idx) -> "LabelSet":
        """The same labels in another order (used by the joint-shuffle control)."""
        idx = [int(i) for i in idx]
        return LabelSet([self.labels[i] for i in idx], self.source, self.gallery,
                        None if self.index is None else [self.index[i] for i in idx], dict(self.meta))


def ground_truth_labels(concepts: list[str]) -> LabelSet:
    """Training labels (as in Thought2Text) and the clearly marked oracle reference. Never an EEG result."""
    return LabelSet([clean_concept(c) for c in concepts], GROUND_TRUTH)


def _csls(sim: np.ndarray, k: int) -> np.ndarray:
    """Cross-domain similarity local scaling: 2*S_ij - r_q(i) - r_c(j). r_c(j) is the mean similarity of
    candidate j to its k nearest QUERIES, so the correction for one sample depends on the other samples in
    the query batch (transductive)."""
    kq, kc = min(k, sim.shape[1]), min(k, sim.shape[0])
    r_q = -np.sort(-sim, axis=1)[:, :kq].mean(axis=1, keepdims=True)
    r_c = -np.sort(-sim, axis=0)[:kc, :].mean(axis=0, keepdims=True)
    return 2.0 * sim - r_q - r_c


def predict_labels(z_query, z_candidates, candidate_concepts: list[str], gallery: str,
                   method: str = "raw", csls_k: int = 10) -> LabelSet:
    """Label every query by its best-matching candidate picture.

    z_query (N, D) and z_candidates (M, D) must be unit-length vectors in the same space.
    candidate_concepts[j] is the concept of candidate picture j; it is a property of the gallery, not of
    the query, so no information about which picture the subject saw enters here.
    method: "raw" cosine, or "csls" (see _csls; uses the whole query batch).
    """
    zq = np.asarray(z_query.detach().cpu().numpy() if hasattr(z_query, "detach") else z_query, dtype=np.float64)
    zc = np.asarray(z_candidates.detach().cpu().numpy() if hasattr(z_candidates, "detach") else z_candidates,
                    dtype=np.float64)
    if zq.ndim != 2 or zc.ndim != 2 or zq.shape[1] != zc.shape[1]:
        raise ValueError(f"query {zq.shape} and candidates {zc.shape} must be 2-D with the same width")
    if len(candidate_concepts) != zc.shape[0]:
        raise ValueError(f"{len(candidate_concepts)} candidate concepts for {zc.shape[0]} candidate vectors")
    if method == "raw":                                          # in chunks: the training gallery has 15,800 pictures
        idx = np.concatenate([(zq[s: s + 2048] @ zc.T).argmax(axis=1) for s in range(0, len(zq), 2048)])
    elif method == "csls":
        idx = _csls(zq @ zc.T, int(csls_k)).argmax(axis=1)
    else:
        raise ValueError(f"unknown retrieval method {method!r}")
    return LabelSet([clean_concept(candidate_concepts[j]) for j in idx], EEG_RETRIEVAL, gallery,
                    [int(j) for j in idx], {"method": method, "csls_k": int(csls_k) if method == "csls" else None,
                                            "n_candidates": int(zc.shape[0])})


def label_correct(labels: LabelSet | list[str], true_concepts: list[str]) -> list[bool]:
    """For analysis only (splitting results by right / wrong label). Compares cleaned names."""
    lab = labels.labels if isinstance(labels, LabelSet) else list(labels)
    if len(lab) != len(true_concepts):
        raise ValueError("labels and concepts differ in length")
    return [a == clean_concept(c) for a, c in zip(lab, true_concepts)]


def assert_no_ground_truth(labels: LabelSet | None, system: str, is_reference: bool) -> None:
    """Ground-truth labels are allowed in training and in systems declared as references (`ref:` prefix),
    nowhere else."""
    if labels is None or labels.source != GROUND_TRUTH:
        return
    if not is_reference:
        raise LabelLeakError(
            f"system {system!r} is an evaluated EEG path but was given ground-truth labels; "
            "inference labels must come from EEG retrieval (label_path.predict_labels)")


def user_content(instruction: str, label: str | None, with_soft: bool, soft_placeholder: str,
                 template: str = "{soft} {label} {instruction}") -> str:
    """Text of the user turn. Missing parts are dropped and the spaces around them collapsed.

    Default template follows Thought2Text ("<image> <label_string> Describe ..."). Without a soft token the
    placeholder is removed entirely (Thought2Text's ONLY_OBJ script leaves the literal string "<image>" in
    the prompt; that detail is not copied).
    """
    text = template.format(soft=soft_placeholder if with_soft else "", label=label or "", instruction=instruction)
    text = " ".join(text.split())
    if with_soft:
        # the soft tokens are spliced in at the placeholder; keep the layout "[soft]rest" without a space
        # between them when the placeholder leads, as in the label-free stage-6 prompt
        text = text.replace(soft_placeholder + " ", soft_placeholder, 1) if text.startswith(soft_placeholder) else text
    return text
