"""Skip-if-finished checks for the Thought2Text pipeline (opt-in: `--resume` / `T2T_RESUME=1`).

GPU sessions on the cluster can be cancelled at any time. With `--resume` a restarted pipeline skips every unit
whose outputs are complete and still match the current configuration:

* Stage 1: `summary.json` + `best.pt` of the same run name, protocol, seed and training settings.
* Stage 2/3: one unit = (LLM, protocol, scope, mode). Finished when `summary.json`, the selected projector and
  `config.yaml` exist, the Stage-1 checkpoint has the same sha256, and the training-relevant config is unchanged.
* Inference: see `run_t2t_infer(resume=True)` (finished variants are skipped, unfinished ones continue row by row).
* Evaluation: a scope is skipped when its `summary.json` is newer than every prediction CSV it covers.
* Inside a training run (Stage 1, Stage 2, each Stage 3 unit) the state after every finished epoch is saved
  (`resume_state*.pt`: weights, optimizer, scheduler, data-order generator, random-number states, history), so a
  cancelled run continues with the next epoch instead of starting over. The file is removed when the run finishes.

Each unit starts from `set_seed(seed)` and a freshly built projector, so skipping finished units does not change
the units that still run. In resume mode a run that was cut off and continued gives the same weights and captions
as one that was not (tested on CPU; GPU arithmetic can add its usual run-to-run differences). Two details differ
from a run without `--resume`, both only in which random numbers are drawn: the seed is set again before the
Stage-3 EEG embeddings are extracted, and sampled inference variants are seeded per row.
Without `--resume` nothing here is used.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch

import yaml

from ..utils import sha256_file
from .protocol import resolve_protocol

# config sections that define a Stage 2/3 training unit (the output paths cover tag, LLM, protocol, scope, mode)
_S23_SECTIONS = ("data", "llm", "train", "stage1")
_S1_SECTIONS = ("data", "model", "train")


def _plain(obj: Any) -> Any:
    """Config -> plain JSON-like structure (so a YAML round trip compares equal)."""
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def stage1_done(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Summary of a finished Stage-1 run with the same settings, else None."""
    exp = cfg["experiment"]
    out_root, name = Path(exp["output_root"]), str(exp["name"])
    res_dir = out_root / "results" / "t2t" / "stage1" / name
    ckpt = out_root / "checkpoints" / "t2t" / "stage1" / name / "best.pt"
    summary = _read_json(res_dir / "summary.json")
    marker = _read_json(res_dir / "resume_key.json")
    if summary is None or marker is None or not ckpt.exists():
        return None
    return summary if marker == stage1_key(cfg) else None


def stage1_key(cfg: dict[str, Any]) -> dict[str, Any]:
    return _plain({
        "protocol": resolve_protocol(cfg)["stage1"],
        "seed": int(cfg["experiment"].get("seed", 42)),
        **{k: cfg.get(k, {}) for k in _S1_SECTIONS},
    })


def write_stage1_key(cfg: dict[str, Any]) -> None:
    exp = cfg["experiment"]
    res_dir = Path(exp["output_root"]) / "results" / "t2t" / "stage1" / str(exp["name"])
    (res_dir / "resume_key.json").write_text(json.dumps(stage1_key(cfg), indent=2, sort_keys=True), encoding="utf-8")


def stage23_done(
    cfg: dict[str, Any],
    *,
    subject: int,
    no_stage2: bool,
    stage1_ckpt_override: str | Path | None = None,
) -> dict[str, Any] | None:
    """Summary of a finished Stage 2/3 unit that matches the current configuration, else None."""
    from .train_stage23 import llm_slug  # local import: train_stage23 pulls in torch/transformers

    proto = resolve_protocol(cfg)
    exp, tr = cfg["experiment"], cfg.get("train", {})
    out_root, tag, slug = Path(exp["output_root"]), str(exp["tag"]), llm_slug(str(cfg["llm"]["name"]))
    scope = "all" if int(subject) == 0 else f"subject-{int(subject)}"
    mode = "no_stage2" if no_stage2 else "all"
    select = str(tr.get("select_checkpoint", "last" if proto["name"] == "author" else "best"))
    run_dir = out_root / "results" / "t2t" / tag / slug / proto["name"] / scope / mode
    ckpt = out_root / "checkpoints" / "t2t" / tag / slug / proto["name"] / scope / mode / f"projector_{select}.pt"

    summary = _read_json(run_dir / "summary.json")
    if summary is None or not ckpt.exists() or not (run_dir / "config.yaml").exists():
        return None
    try:
        old = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    s1_path = Path(stage1_ckpt_override or cfg["stage1"]["checkpoint"])
    if not s1_path.exists() or summary.get("stage1_checkpoint_sha256") != sha256_file(s1_path):
        return None
    if summary.get("select_checkpoint") != select or int(summary.get("subject", -1)) != int(subject):
        return None
    old_proto = dict(old.get("resolved_protocol") or {})
    old_proto.setdefault("splits", {"single_split_align": "position"})   # runs made before this switch existed
    if _plain(old_proto) != _plain(proto):
        return None
    if int(old.get("experiment", {}).get("seed", 42)) != int(exp.get("seed", 42)):
        return None
    for sec in _S23_SECTIONS:
        a, b = dict(old.get(sec) or {}), dict(cfg.get(sec) or {})
        if sec == "data":                       # the unit's subject is passed separately (subject_override)
            a.pop("subject", None)
            b.pop("subject", None)
        if _plain(a) != _plain(b):
            return None
    return summary


def eval_done(infer_dir: Path, eval_dir: Path, variants: Sequence[str], judge_mode: str,
              compute_bert: bool) -> dict[str, Any] | None:
    """Summary of a finished evaluation that covers every prediction CSV present and is newer than all of them."""
    summary_p = eval_dir / "summary.json"
    summary = _read_json(summary_p)
    if summary is None:
        return None
    if str(summary.get("judge_mode")) != str(judge_mode) or bool(summary.get("compute_bert")) != bool(compute_bert):
        return None
    present = [v for v in variants if (infer_dir / f"{v}.csv").exists()]
    if not present or set(summary.get("variants", {})) != set(present):
        return None
    t = summary_p.stat().st_mtime
    if any((infer_dir / f"{v}.csv").stat().st_mtime > t for v in present):
        return None
    return summary


# ---------------------------------------------------------------------------------------------------------------
# epoch-level state for a training run
# ---------------------------------------------------------------------------------------------------------------
def rng_state() -> dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def set_rng_state(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def state_dict_sha(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_epoch_state(path: Path, key: Any, payload: dict[str, Any]) -> None:
    """Write `payload` (+ key and random-number states) so that a half-written file never replaces a good one."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"key": _plain(key), "rng": rng_state(), **payload}, tmp)
    os.replace(tmp, path)


def load_epoch_state(path: Path, key: Any) -> dict[str, Any] | None:
    """State saved by `save_epoch_state` for the same key, else None (missing, unreadable or another setting)."""
    if not path.exists():
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - an unreadable state file just means: start this run from the beginning
        return None
    return blob if isinstance(blob, dict) and blob.get("key") == _plain(key) else None
