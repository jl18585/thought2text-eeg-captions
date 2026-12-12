"""Run the frozen Stage-2 token-distillation experiment (see TOKEN_KD.md)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import copy
import hashlib
import json
from pathlib import Path

from ..config import load_config
from ..utils import sha256_file
from .protocol import resolve_protocol
from .resume import stage1_done, stage23_done, write_stage1_key
from .token_kd import GROUPS
from .train_stage1 import run_t2t_stage1
from .train_stage23 import llm_slug, run_t2t_stage23


def fingerprint(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:16]


@contextmanager
def run_lock(root, key):
    directory = Path(root) / "checkpoints/t2t/kd_locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (fingerprint(key) + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def stage1(cfg):
    with run_lock(cfg["experiment"]["output_root"], cfg["experiment"]["name"]):
        return _stage1(cfg)


def _stage1(cfg):
    summary = stage1_done(cfg)
    if summary is None:
        summary = run_t2t_stage1(cfg, resume=True)
        write_stage1_key(cfg)
    return Path(summary["checkpoint_best"])


def configure(args):
    s1 = load_config("configs/t2t/stage1_clean.yaml", args.stage1_set)
    s23 = load_config(args.llm_config)
    if resolve_protocol(s23)["name"] != "clean" or resolve_protocol(s1)["name"] != "clean":
        raise ValueError("The experiment requires clean Stage 1 and Stage 2/3")
    if s1["data"] != s23["data"] or s1["data"]["subject"] != 0:
        raise ValueError("Use matching all-subject data settings")
    root = Path(s1["experiment"]["output_root"])
    name = s23["llm"]["name"]
    slug = llm_slug(name)
    split_hash = sha256_file(s1["data"]["splits_all_path"])
    split_identity = {"data": s1["data"], "split_sha256": split_hash}
    teacher_tag = "kd_teacher_" + fingerprint([split_identity, s23["llm"], s23["train"], resolve_protocol(s23), 42])
    tc = copy.deepcopy(s23)
    tc["experiment"].update(tag=teacher_tag, seed=42)
    teacher = root / "checkpoints" / "t2t" / teacher_tag / slug / "clean/stage2_shared/projector_best.pt"
    s1["experiment"]["seed"] = args.seed
    # Exactly the original MSE path, including initialization and optimizer.
    base = copy.deepcopy(s1)
    base["experiment"]["name"] = f"kd_A_s{args.seed}_" + fingerprint([split_identity, s1["train"], s1["model"]])
    base_path = root / "checkpoints/t2t/stage1" / base["experiment"]["name"] / "best.pt"
    if args.group == "A":
        s1 = copy.deepcopy(base)
    elif args.action != "prepare":
        cfg = dict(group=args.group, teacher=str(teacher), llm=name, dtype=s23["llm"]["dtype"],
                   delta=args.delta, reg_weight=args.reg_weight, token_weight=args.token_weight,
                   microbatch=args.microbatch, temperature=args.temperature, pair_seed=args.pair_seed,
                   teacher_sha256=sha256_file(teacher) if args.group in "CDEF" else None,
                   split_sha256=split_hash, protocol=resolve_protocol(s23))
        s1["train"]["token_objective"] = cfg
        s1["experiment"]["name"] = f"kd_{args.group}_s{args.seed}_" + fingerprint([base["experiment"]["name"], cfg])
    s1_path = root / "checkpoints/t2t/stage1" / s1["experiment"]["name"] / "best.pt"
    tag = s1["experiment"]["name"] + "_" + teacher_tag
    s23["experiment"].update(tag=tag, seed=args.seed)
    s23["stage1"]["checkpoint"] = str(s1_path)
    if teacher.exists():
        s23["train"].update(shared_image_projector=str(teacher), shared_image_projector_sha256=sha256_file(teacher))
    return base, base_path, s1, s23, tc, teacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "probe", "train", "adapt", "infer", "controls"])
    parser.add_argument("--group", choices=GROUPS, default="A")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-pair-seed", type=int, default=2023)
    parser.add_argument("--pair-seed", type=int, default=2023)
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--reg-weight", type=float, default=0.5)
    parser.add_argument("--token-weight", type=float, default=0.5)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--llm-config", default="configs/t2t/mistral_7b_v03_clean.yaml")
    parser.add_argument("--stage1-set", nargs="*", default=[], help="Identical train.* budget overrides for all arms")
    parser.add_argument("--phase", choices=["stage2", "stage3", "both"], default="both")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="For controls only")
    parser.add_argument("--limit", type=int, help="Cap diagnostic examples after constructing the full pairing")
    args = parser.parse_args()
    if any(not x.startswith("train.") for x in args.stage1_set) or (args.limit is not None and args.limit < 1):
        parser.error("Use train.* overrides and positive limits")
    base, baseline, s1, cfg, tc, teacher = configure(args)
    tag = cfg["experiment"]["tag"]
    root = Path(cfg["experiment"]["output_root"])
    print(f"group={args.group} seed={args.seed} tag={tag} teacher={teacher}", flush=True)
    if args.action == "prepare":
        baseline = stage1(base)
        with run_lock(root, tc["experiment"]["tag"]):
            run_t2t_stage23(tc, stage1_ckpt_override=baseline, stage2_only=True, resume=True)
    elif args.action == "train":
        stage1(s1)
    elif args.action == "adapt":
        if not teacher.is_file():
            raise FileNotFoundError("Run prepare first")
        with run_lock(root, [tag, "adapt"]):
            if not stage23_done(cfg, subject=0, no_stage2=False):
                run_t2t_stage23(cfg, resume=True)
    elif args.action == "infer":
        from .infer import run_t2t_infer

        with run_lock(root, [tag, "infer"]):
            run_t2t_infer(cfg, variants=["ALL", "ONLY_EEG", "ONLY_OBJ", "OBJ+RAND_EMB"], resume=True)
    else:
        from .kd_controls import generate_controls

        with run_lock(root, [tag, args.action, args.split, args.eval_pair_seed, args.limit]):
            generate_controls(cfg, teacher, baseline, args.action, args.split, args.eval_pair_seed, args.limit, args.phase)
    print(f"results={root / 'results/t2t' / tag}", flush=True)


if __name__ == "__main__":
    main()
