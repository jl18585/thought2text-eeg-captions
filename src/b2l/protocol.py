"""The frozen experiment protocol: loading, consistency checks against the repository, experiment manifest.

`check_protocol` compares protocol/b2t_protocol_v2.yaml with what is actually in the repository: file
hashes, the split (including concept isolation), and every setting of configs/b2t/*.yaml that the protocol
fixes, for every group (k1 = paper-method comparison, k16 = engineering extension). It needs no data outside
the repository and no GPU.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import yaml

from .config import REPO_ROOT, load_config, repo_path
from .data.preprocess import validate_split
from .utils import sha256_file

DEFAULT_PROTOCOL = "protocol/b2t_protocol_v2.yaml"


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> dict:
    with open(repo_path(path)) as f:
        return yaml.safe_load(f)


def group_overrides(P: dict, group: str) -> list[str]:
    """Config overrides that define a group. The group fixes the tag and the number of soft tokens; nothing else."""
    if group not in P["groups"]:
        raise KeyError(f"unknown group {group!r}; the protocol defines {sorted(P['groups'])}")
    g = P["groups"][group]
    return [f"b2t.tag={g['tag']}", f"b2t.adapter.n_soft_tokens={int(g['n_soft_tokens'])}"]


def experiment_entry(P: dict, exp_id: str) -> dict:
    for e in P["experiments"]:
        if e["id"] == exp_id:
            return e
    raise KeyError(f"experiment {exp_id!r} is not in the protocol")


def assert_in_group(P: dict, exp_id: str, group: str) -> None:
    e = experiment_entry(P, exp_id)
    if group not in e.get("groups", list(P["groups"])):
        raise ValueError(f"experiment {exp_id!r} is defined for group(s) {e.get('groups')}, not {group!r}")


def _cfg(path: str, sets: list[str] | None = None) -> dict:
    os.environ.setdefault("B2L_ROOT", "/tmp/b2l-unset")          # paths are not used by the checks
    return load_config(path, sets)


def systems_of(cfg: dict) -> list[str]:
    """Caption sets an experiment writes for the test split (same logic as b2t_run.run_caption)."""
    from .caption_systems import image_plan, system_plan
    B = cfg["b2t"]
    lab = bool((B.get("labels") or {}).get("enabled", False))
    if B["vectors"].get("input", "eeg") == "image":
        return [p["system"] for p in image_plan(lab)]
    return [p["system"] for p in system_plan(lab, True, lab and B["generate"].get("reference_label", True))]


def check_protocol(P: dict) -> list[tuple[str, str]]:
    """-> [(PASS|FAIL, message)]."""
    out: list[tuple[str, str]] = []

    def chk(ok: bool, msg: str) -> None:
        out.append(("PASS" if ok else "FAIL", msg))

    def same(name: str, got, want) -> None:
        chk(got == want, f"{name}: config {got!r} == protocol {want!r}" if got == want else f"{name}: config has {got!r}, protocol says {want!r}")

    # ---- files and hashes
    D, C = P["data"], P["captions"]
    for label, ent in [("train manifest", D["manifests"]["train"]), ("test manifest", D["manifests"]["test"]),
                       ("split", D["split"]), ("train captions", C["files"]["train"]), ("test captions", C["files"]["test"])]:
        p = repo_path(ent["file"])
        chk(p.exists() and sha256_file(p) == ent["sha256"], f"{label} {ent['file']} matches the recorded sha256")

    # ---- split content and concept isolation
    split = json.loads(repo_path(D["split"]["file"]).read_text())
    for k in ("mode", "seed", "n_train", "n_val", "train_hash", "val_hash"):
        chk(split[k] == D["split"][k], f"split.{k} = {split[k]!r}")
    errs = validate_split(split, D["train_array"][0], D["split"]["n_val"])
    chk(not errs, f"split file is internally valid {errs or ''}")
    with open(repo_path(D["manifests"]["train"]["file"])) as f:
        man = {int(r["cond_idx"]): r for r in csv.DictReader(f)}
    with open(repo_path(D["manifests"]["test"]["file"])) as f:
        test = list(csv.DictReader(f))
    chk(len(man) == D["train_array"][0] and len(test) == D["test_array"][0], "manifest row counts match the array shapes")
    tr_c = {man[i]["concept_name"] for i in split["train_idx"]}
    va_c = {man[i]["concept_name"] for i in split["val_idx"]}
    te_c = {r["concept_name"] for r in test}
    chk(not (tr_c & va_c), f"validation concepts ({len(va_c)}) do not occur in training ({len(tr_c)} concepts)")
    chk(not (te_c & (tr_c | va_c)), f"test concepts ({len(te_c)}) do not occur in the training partition")
    per = np.bincount([sorted(va_c).index(man[i]["concept_name"]) for i in split["val_idx"]])
    chk(len(va_c) == 74 and set(per.tolist()) == {10}, "validation = 74 concepts x 10 pictures")
    chk({int(r["eeg_reps"]) for r in man.values()} == {D["train_array"][1]} and {int(r["eeg_reps"]) for r in test} == {D["test_array"][1]},
        f"repetitions per condition: {D['train_array'][1]} (train) / {D['test_array'][1]} (test)")
    for part in ("train", "test"):
        with open(repo_path(C["files"][part]["file"])) as f:
            caps = list(csv.DictReader(f))
        ref = [man[i] for i in sorted(man)] if part == "train" else test
        chk([c["img_relpath"] for c in caps] == [r["img_relpath"] for r in ref],
            f"{part} captions are in manifest order (caption i belongs to the picture of condition i)")
    chk(len(te_c) == len(test), "label gallery on the test split: one picture per concept, so predicted picture -> concept name is one-to-one")

    # ---- groups
    G, E = P["generation"], P["evaluation"]
    chk(set(P["groups"]) == {"k1", "k16"} and P["groups"]["k1"]["n_soft_tokens"] == 1 and P["groups"]["k16"]["n_soft_tokens"] == 16,
        "groups: k1 has 1 soft token (paper-method comparison), k16 has 16 (engineering extension)")
    chk(len({g["tag"] for g in P["groups"].values()}) == len(P["groups"]), "every group writes to its own tag")
    raw = _cfg(G["config_base"])
    chk(raw["b2t"]["tag"] is None and raw["b2t"]["adapter"]["n_soft_tokens"] is None,
        "the shared config leaves tag and soft-token count to the group (a run without --group cannot start)")

    # ---- shared generation / evaluation settings, per group
    base_by_group = {}
    for gname, g in P["groups"].items():
        base = _cfg(G["config_base"], group_overrides(P, gname))
        base_by_group[gname] = base
        B, pre = base["b2t"], f"[{gname}] "
        same(pre + "protocol id", B["protocol"], P["protocol"])
        same(pre + "tag / soft tokens", (B["tag"], B["adapter"]["n_soft_tokens"]), (g["tag"], g["n_soft_tokens"]))
        same(pre + "split.mode", base["split"]["mode"], D["split"]["mode"])
        same(pre + "split file", base["split"]["split_file"], D["split"]["file"])
        same(pre + "captions.name", base["captions"]["name"], C["name"])
        same(pre + "llm", (B["llm"]["name"], B["llm"]["dtype"]), (P["models"]["llm"]["name"], P["models"]["llm"]["dtype"]))
        same(pre + "prompt", (B["prompt"]["system"], B["prompt"]["label_template"], B["prompt"]["instruction"]),
             (G["prompt"]["system"], G["prompt"]["template"], G["prompt"]["instruction"]))
        T = B["train"]
        same(pre + "adapter training recipe", {"epochs": T["epochs"], "batch_size": T["batch_size"], "lr": T["lr"], "warmup_steps": T["warmup_steps"],
                                               "grad_clip": T["grad_clip"], "eval_every_steps": T["eval_every_steps"]},
             {k: G["train"][k] for k in ("epochs", "batch_size", "lr", "warmup_steps", "grad_clip", "eval_every_steps")})
        same(pre + "early stop", {k: T["early_stop"][k] for k in ("patience", "min_evals")}, G["train"]["early_stop"])
        same(pre + "checkpoint selection / loss scope", (T["select_by"], T["loss_scope"]), ("val_loss", "caption"))
        dk = ("max_new_tokens", "repetition_penalty", "use_cache", "check_no_cache")
        same(pre + "decoding", {k: B["generate"][k] for k in dk}, {k: G["decoding"][k] for k in dk})
        same(pre + "label retrieval / train filter", (B["labels"]["method"], B["labels"]["train_filter"]), ("raw", G["labels"]["train_filter"]))
        ev = B["evaluation"]
        same(pre + "CLIPScore", (ev["clip"]["weight"], ev["clip"]["model_name"], ev["clip"]["image_features"]), (2.5, P["models"]["clip"]["name"], "clip_vitl14"))
        same(pre + "judge", (ev["judge"]["model_name"], ev["judge"]["dtype"], ev["judge"]["max_new_tokens"]),
             (P["models"]["judge"]["name"], P["models"]["judge"]["dtype"], P["models"]["judge"]["max_new_tokens"]))
        same(pre + "bootstrap", (ev["n_boot"], ev["seed"]), (E["statistics"]["paired_bootstrap"]["n_boot"], E["statistics"]["paired_bootstrap"]["seed"]))
        same(pre + "csls_k", (ev["csls_k"], ev["clip"]["csls_k"]), (E["retrieval"]["csls_k"], E["cap2img"]["csls_k"]))
    b1, b16 = base_by_group["k1"]["b2t"], base_by_group["k16"]["b2t"]
    strip = lambda b: {k: ({kk: vv for kk, vv in v.items() if kk != "n_soft_tokens"} if k == "adapter" else v) for k, v in b.items() if k != "tag"}  # noqa: E731
    chk(strip(b1) == strip(b16), "the two groups differ in nothing but tag and soft-token count")

    # ---- alignment recipe
    al, A = _cfg(P["alignment"]["config"]), P["alignment"]
    same("align split", al["split"]["mode"], D["split"]["mode"])
    same("align temperature", al["loss"]["temperature"], A["routes"]["contrastive"]["temperature"])
    same("align recipe", {"batch_size": al["train"]["batch_size"], "max_epochs": al["train"]["epochs"], "betas": al["train"]["betas"]},
         {k: A["train"][k] for k in ("batch_size", "max_epochs", "betas")})
    same("align early stop", {k: al["train"]["early_stop"][k] for k in ("patience", "min_epochs")}, A["train"]["early_stop"])
    same("align selection", al["train"]["select_by"], "val_top5")
    same("align time window / normalisation", (al["prepare"]["time_window"], al["prepare"]["normalize"]),
         (P["preprocessing"]["time_window"], P["preprocessing"]["normalize"]))
    same("align final-layer tag", al["experiment"]["tag"], A["targets"]["final"]["tag"])

    # ---- experiments
    ids = [e["id"] for e in P["experiments"]]
    chk(len(ids) == len(set(ids)), "experiment ids are unique")
    chk(set(P["core_matrix"]) <= set(ids), "core matrix refers to listed experiments")
    by_id = {e["id"]: e for e in P["experiments"]}
    systems: dict[tuple[str, str], list[str]] = {}
    for e in P["experiments"]:
        for n in e.get("needs", []):
            chk(n in ids, f"{e['id']}: dependency {n} is a listed experiment")
        if "config" not in e:
            continue
        chk(repo_path(e["config"]).exists(), f"{e['id']}: config {e['config']} exists")
        if not repo_path(e["config"]).exists():
            continue
        for gname in e["groups"]:
            base = base_by_group[gname]["b2t"]
            c = _cfg(e["config"], group_overrides(P, gname))
            b, pre = c["b2t"], f"[{gname}] {e['id']}: "
            chk(b["experiment"] == e["id"] and b["protocol"] == P["protocol"] and b["tag"] == P["groups"][gname]["tag"]
                and b["adapter"]["n_soft_tokens"] == P["groups"][gname]["n_soft_tokens"], pre + "config names this experiment, protocol, tag and token count")
            init = b["adapter"].get("init_from")
            chk(init is None or init in e.get("needs", []), pre + f"init_from {init!r} is listed under needs")
            chk(init is None or gname in by_id[init]["groups"], pre + "the adapter it starts from exists in the same group")
            chk(b["adapter"].get("train_enabled", True) or init is not None, pre + "a frozen adapter names its source")
            free = ("input_noise", "loss_scope")
            fixed = {k: v for k, v in b["train"].items() if k not in free} == {k: v for k, v in base["train"].items() if k not in free}
            chk(fixed and b["prompt"] == base["prompt"] and b["llm"] == base["llm"] and b["generate"] == base["generate"]
                and c["captions"] == base_by_group[gname]["captions"] and c["split"] == base_by_group[gname]["split"],
                pre + "recipe, prompt, LLM, decoding, captions and split are the shared ones")
            chk(b["train"].get("input_noise") == G["noise"].get(e["id"]), pre + f"input noise {b['train'].get('input_noise')} as fixed in the protocol")
            want_scope = "prompt_and_caption" if e["id"].endswith("_t2tloss") else "caption"
            chk(b["train"]["loss_scope"] == want_scope, pre + f"loss scope {b['train']['loss_scope']}")
            chk(b["labels"]["train_filter"] == "none", pre + "no training-sample filter")
            systems[(gname, e["id"])] = systems_of(c)

    # ---- paper ablations are inference settings of ONE trained adapter
    pa = P["paper_ablations"]
    for gname in P["groups"]:
        got = systems.get((gname, pa["model"]), [])
        chk(set(pa["settings"]) <= set(got), f"[{gname}] {pa['model']} itself produces ALL, ONLY_OBJ, ONLY_EEG and OBJ+RAND_EMB (no separate models)")
        chk("ONLY_EEG" not in systems.get((gname, "eeg_final"), ["ONLY_EEG"]) and "eeg:real" in systems.get((gname, "eeg_final"), []),
            f"[{gname}] eeg_final is a separate no-label system and produces no caption set named ONLY_EEG")
    for nm, variant in (("all_final_nostage2", "all_final"), ("eeg_final_nostage2", "eeg_final")):
        a_, b_ = _cfg(by_id[nm]["config"], group_overrides(P, "k1"))["b2t"], _cfg(by_id[variant]["config"], group_overrides(P, "k1"))["b2t"]
        drop = lambda x: {k: ({kk: vv for kk, vv in v.items() if kk != "init_from"} if k == "adapter" else v) for k, v in x.items() if k != "experiment"}  # noqa: E731
        chk(a_["adapter"].get("init_from") is None and b_["adapter"].get("init_from") is not None and drop(a_) == drop(b_),
            f"{nm} differs from {variant} only by the missing picture pre-training")
    full, loss = _cfg(by_id["all_final"]["config"], group_overrides(P, "k1"))["b2t"], _cfg(by_id["all_final_t2tloss"]["config"], group_overrides(P, "k1"))["b2t"]
    chk(full["labels"]["enabled"] and full["vectors"]["input"] == "eeg" and full["adapter"]["init_from"] == "img_final_label"
        and full["adapter"].get("train_enabled", True), "all_final: label in the prompt, EEG input, continues the picture-pretrained label adapter")
    chk({k: v for k, v in loss["train"].items() if k != "loss_scope"} == {k: v for k, v in full["train"].items() if k != "loss_scope"}
        and loss["labels"] == full["labels"] and loss["vectors"] == full["vectors"], "all_final_t2tloss differs from all_final only in loss scope (and its own stage-2 adapter)")

    # ---- report sections and comparisons
    seen = []
    for sec, v in P["report_sections"].items():
        for x in v["experiments"] + v.get("optional", []):
            chk((v["group"], x) in systems, f"report section {sec}: {x} is defined for group {v['group']}")
            seen.append((v["group"], x))
    chk(len(seen) == len(set(seen)) and set(seen) == set(systems), "every (group, experiment) run is reported in exactly one section")
    parts = {v["part"]: (sec, v) for sec, v in P["report_sections"].items() if v["part"] != "deferred"}
    chk(sorted(parts) == ["A", "B", "C"] and parts["A"][1]["group"] == "k1" and "all_final" in parts["A"][1]["experiments"]
        and parts["B"][1]["group"] == "k1" and "eeg_final" in parts["B"][1]["experiments"] and parts["C"][1]["group"] == "k16",
        "parts: A = k1 label-assisted baseline with all_final, B = k1 no-label control with eeg_final, C = k16 extension")
    chk(not any(by_id[x]["block"].startswith("improvement") for _, v in parts.values() for x in v["experiments"] + v.get("optional", []))
        and all(sec in P["deferred"] for sec, v in P["report_sections"].items() if v["part"] == "deferred"),
        "improvements are on the deferred list and outside parts A, B, C")
    chk(set(P["core_matrix"]) == {"align_final_contrastive", "align_final_mse"} | set(parts["A"][1]["experiments"]) | set(parts["B"][1]["experiments"]),
        "core matrix = final-layer alignment (contrastive + MSE control) and the experiments of parts A and B (run again as part C)")
    same("adapter reuse defaults", (raw["b2t"]["adapter"]["reuse_compatible"], raw["b2t"]["adapter"]["reuse_from"]), (True, None))
    for cmp_ in E["primary_comparisons"]:
        groups = [g for g in P["groups"] if all((g, cmp_[s]["experiment"]) in systems for s in ("a", "b"))]
        chk(bool(groups), f"comparison '{cmp_['name']}' has both sides in at least one group")
        for g in groups:
            for side in ("a", "b"):
                s = cmp_[side]
                chk(s["system"] in systems[(g, s["experiment"])], f"[{g}] comparison side {s['experiment']} / {s['system']} is produced by that experiment")
    ctl = E["controls"]
    declared = set(ctl["paper_ablations"]) | set(ctl["label_controls"]) | set(ctl["no_label_systems"]) | set(ctl["references_not_eeg"])
    produced = {s for v in systems.values() for s in v}
    chk(produced <= declared, f"every generated caption set is declared in evaluation.controls {sorted(produced - declared) or ''}")
    return out


def comparisons_for(P: dict, group: str) -> list[dict]:
    """Primary comparisons whose two sides both exist in `group`."""
    ok = {e["id"] for e in P["experiments"] if group in e.get("groups", [])}
    return [c for c in P["evaluation"]["primary_comparisons"] if c["a"]["experiment"] in ok and c["b"]["experiment"] in ok]


def experiment_status(P: dict, results_root: str | Path = "results", subject: str | None = None) -> list[dict]:
    """Status of every (group, experiment) from the small result files present under `results_root` (repository
    copy after `collect`, or $B2L_ROOT/results on the server)."""
    root, subject = repo_path(results_root), subject or P["scope"]["subject"]
    section = {(v["group"], x): (sec + (" (optional)" if x in v.get("optional", []) else "")) for sec, v in P["report_sections"].items()
               for x in v["experiments"] + v.get("optional", [])}
    rows = []
    for e in P["experiments"]:
        if e["module"] == "M4":
            f = root / e["outputs"].split("results/", 1)[1]
            route = "mse" if e["id"].endswith("_mse") else "contrastive"
            done = f.exists() and route in json.loads(f.read_text()).get("selected", {})
            rows.append({**e, "group": "shared", "section": "alignment (shared by both groups)", "status": "trained and selected" if done else "not run",
                         "evaluated": False})
            continue
        for g in e["groups"]:
            tag = P["groups"][g]["tag"]
            d = root / "b2t" / subject / tag / e["id"]
            status = ("test captions generated" if (d / "generation.json").exists() else
                      "adapter ready, test captions not generated" if (d / "summary.json").exists() else "not run")
            ev = root / "b2t" / subject / tag / "eval" / "summary.json"
            evaluated = ev.exists() and e["id"] in json.loads(ev.read_text())["experiments"]
            rows.append({**e, "group": g, "tag": tag, "section": section[(g, e["id"])], "status": status, "evaluated": evaluated})
    return rows


def manifest_markdown(P: dict, rows: list[dict]) -> str:
    L = [f"# Experiment manifest — protocol `{P['protocol']}`", "",
         "Generated by `python scripts/b2t.py manifest --write`. Status comes from the result files in `results/`; a run "
         "without result files is listed as **not run** and has no numbers anywhere in the report. No historical score is "
         "carried over into this table.", "",
         "Groups: " + "; ".join(f"`{g}` = {v['role']} (tag `{v['tag']}`, {v['n_soft_tokens']} soft token{'s' if v['n_soft_tokens'] > 1 else ''})"
                                for g, v in P["groups"].items()) + ".", ""]
    order = ["alignment (shared by both groups)"] + [s for s in P["report_sections"]]
    for sec in order:
        rs = [r for r in rows if r["section"].split(" (optional)")[0] == sec]
        if not rs:
            continue
        info = P["report_sections"].get(sec, {})
        if sec.startswith("alignment"):
            rs = [{**r, "status": r["status"] + (" — deferred" if r["block"].startswith("improvement") and r["status"] == "not run" else "")} for r in rs]
        if info.get("part") == "deferred":
            rs = [{**r, "status": r["status"] + (" — deferred" if r["status"] == "not run" else "")} for r in rs]
        L += [f"## {info.get('title', sec)}" + (f" (`{sec}`)" if info else ""), "", "| experiment | group | reproduction level | needs | status | evaluated | how to run |", "|---|---|---|---|---|---|---|"]
        for r in rs:
            cmd = r.get("command") or f"B2L_B2T_GROUP={r['group']} B2L_B2T_EXPS={r['id']} bash scripts/run_on_node.sh b2t_caption"
            opt = " (optional)" if r["section"].endswith("(optional)") else ""
            L.append(f"| `{r['id']}`{opt} | {r['group']} | {r['level']} | {', '.join(r.get('needs', [])) or '–'} | **{r['status']}** | "
                     f"{'yes' if r['evaluated'] else 'no'} | `{cmd}` |")
        L.append("")
    pa = P["paper_ablations"]
    L += ["## Paper ablations", "", f"`ALL`, `ONLY_OBJ`, `ONLY_EEG` and `OBJ+RAND_EMB` are caption sets written by the one trained `{pa['model']}` "
          "adapter of a group (inference ablations). They are not experiments of their own and are never trained separately. "
          "`eeg_final` is a separately trained system without labels and is not the paper's ONLY_EEG.", ""]
    n_run = sum(r["status"] != "not run" for r in rows)
    base = [r for r in rows if not r["block"].startswith("improvement") and not r["section"].endswith("(optional)")]
    L += ["## Deferred", "", "Kept for a later stage, not cancelled, not run together with the baseline: " + "; ".join(P["deferred"]) + ".", "",
          f"{n_run} of {len(rows)} runs have result files; of the {len(base)} runs of this round (alignment for the final layer, parts A, B, C) "
          f"{sum(r['status'] != 'not run' for r in base)}.", ""]
    return "\n".join(L)


__all__ = ["DEFAULT_PROTOCOL", "REPO_ROOT", "load_protocol", "check_protocol", "systems_of", "experiment_status", "manifest_markdown",
           "group_overrides", "assert_in_group", "comparisons_for", "experiment_entry"]
