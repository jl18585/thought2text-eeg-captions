"""Stage-3 adaptation and paired generation controls for the instance-contrastive pilot (validation split).

    python -m b2l.t2t.ic_generation adapt --arm R0            # 5-epoch Stage 3 from the shared clean Stage-2 projector
    python -m b2l.t2t.ic_generation controls --arm R0         # captions for every eligible validation trial
    python -m b2l.t2t.ic_generation pairing                   # only write / verify the fixed pairing

Per validation trial three captions are produced with the arm's adapted projector:
    standard  own EEG, class prompt = the arm's own prediction
    matched   own EEG, class prompt = the prediction of arm R0 (the same prompt for every arm)
    swapped   EEG of the same subject for another picture of the same true class, same prompt as `matched`
The pairing is fixed before any model is loaded: one scoring foil per target picture (same class), one donor
picture per subject x target picture (same class), and target, donor and foil are three different pictures.
The files have the layout `kd_score` reads.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
from typing import Any

import torch

from ..config import load_config
from ..hf_utils import pick_device
from ..utils import git_info, now_str, save_json, sha256_file
from .dataset import CVPR2017TrialDataset, load_raw_cvpr2017, load_split_indices
from .ic_experiment import ARMS, arm_runs, base_config, frozen_checkpoints, out_dir
from .kd_controls import load_encoder
from .kd_experiment import run_lock
from .projector_lm import build_inference_prompt
from .protocol import resolve_protocol
from .resume import stage23_done
from .token_kd import derange_images, load_decoder
from .train_stage23 import llm_slug

LLM_CONFIG = "configs/t2t/mistral_7b_v03_clean.yaml"


def stage3_config(arm: str, args) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Stage-3 settings of an arm: its epoch-N encoder, the frozen shared image projector, the original budget."""
    runs = arm_runs(args)
    cfg = load_config(LLM_CONFIG)
    s1 = base_config(args.seed)
    if resolve_protocol(cfg)["name"] != "clean" or cfg["data"] != s1["data"]:
        raise ValueError("Stage 3 must use the clean protocol and the Stage-1 data settings")
    teacher = frozen_checkpoints(args.seed)["teacher/stage2_shared/projector_best.pt"]
    teacher_path = Path(teacher["path"])
    if sha256_file(teacher_path) != teacher["sha256"]:
        raise ValueError("shared Stage-2 projector differs from the frozen manifest")
    teacher_tag = teacher_path.parents[3].name
    cfg["experiment"].update(tag=f"{runs[arm]['name']}_{teacher_tag}", seed=int(args.seed))
    cfg["stage1"]["checkpoint"] = str(runs[arm]["final"])
    cfg["train"].update(shared_image_projector=str(teacher_path), shared_image_projector_sha256=teacher["sha256"])
    return cfg, runs, teacher_path


def run_adapt(args) -> None:
    from .train_stage23 import run_t2t_stage23

    cfg, _, _ = stage3_config(args.arm, args)
    tag = cfg["experiment"]["tag"]
    root = Path(cfg["experiment"]["output_root"])
    print(f"arm={args.arm} tag={tag} stage1={cfg['stage1']['checkpoint']}", flush=True)
    with run_lock(root, [tag, "adapt"]):
        if not stage23_done(cfg, subject=0, no_stage2=False):
            run_t2t_stage23(cfg, resume=True)
    print(f"results={root / 'results/t2t' / tag}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# fixed pairing
# ---------------------------------------------------------------------------------------------------------------
def build_pairing(trials: list[dict[str, Any]], seed: int, tries: int = 2000) -> dict[str, Any]:
    """Foil per target picture and donor per subject x target picture; target, donor, foil all different.

    `trials`: dicts with record_idx, subject, image_id, label (true class). Foils: a derangement of the pictures
    of each class. Donors: per subject a derangement of the pictures that subject saw in the class, drawn until
    no donor equals the target's foil (when that is impossible the trial is excluded and counted).
    """
    foils = derange_images([(t["label"], t["image_id"]) for t in trials], seed)
    by_subject: dict[int, dict[int, list[int]]] = {}
    for t in trials:
        group = by_subject.setdefault(int(t["subject"]), {}).setdefault(int(t["label"]), [])
        if int(t["image_id"]) not in group:
            group.append(int(t["image_id"]))
    donors: dict[tuple[int, int], int] = {}
    for sub in sorted(by_subject):
        for label in sorted(by_subject[sub]):
            ids = sorted(by_subject[sub][label])
            if len(ids) < 2:
                continue
            rng = random.Random(seed * 1_000_003 + sub * 1009 + label)
            best, best_conflicts = None, None
            for _ in range(tries):
                order = ids[:]
                rng.shuffle(order)
                mapping = dict(zip(order, order[1:] + order[:1]))
                conflicts = sum(1 for i, j in mapping.items() if foils.get(i) == j)
                if best is None or conflicts < best_conflicts:
                    best, best_conflicts = mapping, conflicts
                if conflicts == 0:
                    break
            donors.update({(sub, i): j for i, j in best.items()})
    rows, excluded = [], {"class has one validation picture": 0, "subject saw one picture of the class": 0,
                          "the only possible donor is the scoring foil": 0}
    for t in trials:
        i, sub = int(t["image_id"]), int(t["subject"])
        if i not in foils:
            excluded["class has one validation picture"] += 1
        elif (sub, i) not in donors:
            excluded["subject saw one picture of the class"] += 1
        elif donors[(sub, i)] == foils[i]:
            excluded["the only possible donor is the scoring foil"] += 1
        else:
            rows.append({"record_idx": int(t["record_idx"]), "subject": sub, "image_id": i, "label": int(t["label"]),
                         "foil_id": int(foils[i]), "donor_id": int(donors[(sub, i)])})
    bad = [r for r in rows if len({r["image_id"], r["foil_id"], r["donor_id"]}) != 3]
    if bad:
        raise RuntimeError("pairing produced a trial whose target, donor and foil are not three pictures")
    return {"pair_seed": int(seed), "candidates": len(trials), "eligible": len(rows),
            "coverage": len(rows) / max(1, len(trials)), "excluded": excluded,
            "target_pictures": len({r["image_id"] for r in rows}), "rows": rows}


def val_dataset(cfg: dict[str, Any], split: str = "val") -> CVPR2017TrialDataset:
    d = cfg["data"]
    raw = load_raw_cvpr2017(d["eeg_dataset"], subject=0)
    idx, _ = load_split_indices(raw, d["splits_all_path"], split, d["split_num"], d["len_min"], d["len_max"])
    return CVPR2017TrialDataset(raw, idx, d["image_dir"], None, d["time_low"], d["time_high"])


def pairing_file(cfg: dict[str, Any], args) -> Path:
    return out_dir(cfg, args.seed) / "generation" / f"pairing_val_seed{args.pair_seed}.json"


def fixed_pairing(cfg: dict[str, Any], ds: CVPR2017TrialDataset, args) -> dict[str, Any]:
    """Build the pairing from the validation trial list alone; an existing file must be identical."""
    recs = ds.raw.records
    trials = [{"record_idx": i, "subject": int(recs[i]["subject"]), "image_id": int(recs[i]["image"]),
               "label": int(recs[i]["label"])} for i in ds.indices]
    pairing = build_pairing(trials, args.pair_seed)
    pairing.update(split="val", split_sha256=sha256_file(cfg["data"]["splits_all_path"]),
                   rule="foil: another validation picture of the target's class, one per target picture; donor: "
                        "another picture of the class seen by the same subject; target, donor and foil differ")
    path = pairing_file(cfg, args)
    if path.exists():
        old = json.loads(path.read_text())
        if old["rows"] != pairing["rows"]:
            raise RuntimeError(f"{path} holds another pairing; refusing to mix pairings")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json({**pairing, "created": now_str(), "git": git_info()}, path)
    return pairing


# ---------------------------------------------------------------------------------------------------------------
# captions
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_controls(args) -> Path:
    cfg, runs, teacher = stage3_config(args.arm, args)
    proto = resolve_protocol(cfg)
    dev = pick_device(cfg["llm"].get("device", "auto"))
    name = cfg["llm"]["name"]
    root = Path(cfg["experiment"]["output_root"])
    tag = cfg["experiment"]["tag"]
    ds = val_dataset(cfg)
    pairing = fixed_pairing(cfg, ds, args)
    selected = pairing["rows"][: args.limit] if args.limit else pairing["rows"]
    out = root / "results/t2t" / tag / llm_slug(name) / "clean/all/controls"
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"ic_controls_val_pairs{args.pair_seed}_" + (f"limit{args.limit}" if args.limit else "full")
    target = out / f"{suffix}_stage3.jsonl"
    partial = out / f"{suffix}_stage3.partial.jsonl"
    if target.exists():
        print(f"exists: {target}", flush=True)
        return target
    with run_lock(root, [tag, "ic_controls", args.pair_seed, args.limit]):
        enc, native_labels = load_encoder(runs[args.arm]["final"], dev)
        fixed, fixed_labels = load_encoder(runs["R0"]["final"], dev)
        projector = root / "checkpoints/t2t" / tag / llm_slug(name) / "clean/all/all/projector_best.pt"
        blob = torch.load(projector, map_location="cpu", weights_only=False)
        student_sha = sha256_file(runs[args.arm]["final"])
        if blob["stage1_checkpoint_sha256"] != student_sha:
            raise ValueError("Stage-3 projector belongs to a different encoder")
        # one encoder pass over the split: vectors and both label predictions for every trial
        info: dict[int, dict[str, Any]] = {}
        by_subject_image: dict[tuple[int, int], int] = {}
        for pos in range(len(ds)):
            item = ds[pos]
            eeg = item["eeg"][None].to(dev)
            vector, logits = enc(eeg)
            info[item["record_idx"]] = {
                **{k: item[k] for k in ("record_idx", "subject", "image_id", "image_path", "label_string", "caption")},
                "vector": vector[0].cpu(), "native_label": native_labels[int(logits.argmax())],
                "fixed_label": fixed_labels[int(fixed(eeg)[1].argmax())]}
            by_subject_image.setdefault((item["subject"], item["image_id"]), item["record_idx"])
        path_of = {v["image_id"]: v["image_path"] for v in info.values()}
        del fixed
        decoder = load_decoder(teacher, name, dev, cfg["llm"]["dtype"])
        decoder.mm_proj.load_state_dict(blob["mm_proj"])
        done: dict[int, dict[str, Any]] = {}
        if partial.exists():
            for line in partial.read_text().splitlines():
                r = json.loads(line)
                done[r["record_idx"]] = r
            print(f"resume: {len(done)} rows already written", flush=True)
        kw = dict(max_new_tokens=proto["decoding"]["max_new_tokens"],
                  repetition_penalty=proto["decoding"]["repetition_penalty"], do_sample=False)
        with partial.open("a") as sink:
            for n, pair in enumerate(selected):
                if pair["record_idx"] in done:
                    continue
                row = info[pair["record_idx"]]
                donor = info[by_subject_image[(pair["subject"], pair["donor_id"])]]
                if (row["image_id"], row["subject"]) != (pair["image_id"], pair["subject"]) or \
                        donor["label_string"] != row["label_string"] or donor["subject"] != row["subject"]:
                    raise RuntimeError("pairing does not match the trial list")
                result = {k: v for k, v in row.items() if k != "vector"}
                result.update(foil_id=pair["foil_id"], foil_path=path_of[pair["foil_id"]], donor_id=pair["donor_id"],
                              donor_record_idx=donor["record_idx"])
                prompt = build_inference_prompt(decoder.tok, "ALL", row["fixed_label"], proto, name)
                for cond, source in (("matched", row), ("swapped", donor)):
                    result[cond], _ = decoder.generate_from_embed(source["vector"], prompt["pre_ids"], prompt["suf_ids"], **kw)
                result["standard"] = result["matched"]
                if row["native_label"] != row["fixed_label"]:
                    native = build_inference_prompt(decoder.tok, "ALL", row["native_label"], proto, name)
                    result["standard"], _ = decoder.generate_from_embed(row["vector"], native["pre_ids"], native["suf_ids"], **kw)
                sink.write(json.dumps(result, ensure_ascii=False) + "\n")
                sink.flush()
                done[pair["record_idx"]] = result
                if (n + 1) % 100 == 0:
                    print(f"{n + 1}/{len(selected)}", flush=True)
        results = [done[p["record_idx"]] for p in selected]
        tmp = target.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
        tmp.replace(target)
        partial.unlink()
        save_json({"split": "val", "pair_seed": args.pair_seed, "candidates": pairing["candidates"],
                   "eligible": pairing["eligible"], "selected": len(results), "excluded": pairing["excluded"],
                   "arm": args.arm, "teacher": sha256_file(teacher), "model": name, "student": student_sha,
                   "fixed_classifier": sha256_file(runs["R0"]["final"]), "fixed_classifier_arm": "R0",
                   "stage3_projector": sha256_file(projector), "pairing_file": str(pairing_file(cfg, args)),
                   "split_sha256": sha256_file(cfg["data"]["splits_all_path"]), "decoding": kw,
                   "git": git_info(), "created": now_str()}, target.with_suffix(".meta.json"))
    print(target, flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["adapt", "controls", "pairing"])
    parser.add_argument("--arm", choices=list(ARMS), default="R0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10, help="Stage-1 epochs of the arms (selects their checkpoints)")
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--target-ratio", type=float, default=0.2)
    parser.add_argument("--pair-seed", type=int, default=2023)
    parser.add_argument("--limit", type=int, help="first N eligible trials only (smoke)")
    args = parser.parse_args()
    if args.action == "adapt":
        run_adapt(args)
    elif args.action == "controls":
        run_controls(args)
    else:
        cfg = base_config(args.seed)
        p = fixed_pairing(cfg, val_dataset(cfg), args)
        print(json.dumps({k: v for k, v in p.items() if k != "rows"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
