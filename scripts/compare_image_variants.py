#!/usr/bin/env python
"""Table of picture-vector adapter settings (stage 6, tags with a common prefix), from the files in results/.

    python scripts/compare_image_variants.py results sub-01 v3s_img_          # -> results/stage6/sub-01/image_variants_v3s_img.md

Reads <results>/stage6/<subject>/<tag>/image_clip_vitl14/summary.json of every tag that starts with the prefix.
Runs on a laptop (no GPU, no model).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    root, subject, prefix = Path(sys.argv[1]) / "stage6" / sys.argv[2], sys.argv[2], sys.argv[3]
    rows = []
    for d in sorted(root.glob(prefix + "*")):
        p = d / "image_clip_vitl14" / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        dev = s.get("dev_unseen_concepts") or {}
        g, gs = dev.get("generation", {}), dev.get("generation_shuffled", {})
        rows.append({
            "tag": d.name, "k": s["adapter"].get("n_tokens", 1), "params": s["adapter"]["trainable_params"],
            "epochs": s["train"]["epochs_max"] if "epochs_max" in s["train"] else s["config"]["train"]["epochs"],
            "best_step": s["best_step"], "steps": s["train"]["steps_run"], "stop": s["train"].get("stop_reason", ""),
            "val_loss": s["validation_best"]["loss"], "val_shuf": s["validation_best"]["loss_shuffled_eeg"],
            "val_obj": s["generation_best"]["real"]["object_rate"],
            "val_obj_seen": (dev.get("val_seen_concepts_only") or {}).get("object_rate"),
            "dev_loss": dev.get("loss"), "dev_obj": round(g["object_rate"] * g["n"]) if g else None, "dev_n": g.get("n"),
            "dev_obj_shuf": round(gs["object_rate"] * gs["n"]) if gs else None,
            "n_concepts": dev.get("n_concepts"), "n_images": dev.get("n_images"), "captions": s.get("captions", {}).get("name", ""),
        })
    if not rows:
        print(f"no tags starting with {prefix!r} under {root}")
        return 1
    rows.sort(key=lambda r: (r["k"], r["epochs"]))
    r0 = rows[0]
    L = [f"# Picture-vector adapters, tags `{prefix}*` ({subject})", "",
         "The adapter reads the CLIP vector of the picture (no EEG) and writes k soft-prompt vectors for the frozen LLM. "
         f"Reference captions: `{r0['captions']}`. **Unseen concepts** = {r0['n_concepts']} training concepts kept out of "
         f"adapter training ({r0['n_images']} pictures for the loss, {r0['dev_n']} of them for generated captions); the test "
         "split is not used here.", "",
         "| tag | k | trainable parameters | epochs | best step / steps | val loss | val: object named (seen concepts) | "
         "unseen concepts: loss | unseen concepts: object named | with shuffled vectors |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['tag']}` | {r['k']} | {r['params']:,} | {r['epochs']} | {r['best_step']} / {r['steps']} | {r['val_loss']:.3f} | "
                 f"{100 * r['val_obj_seen']:.1f}% | {r['dev_loss']:.3f} | {r['dev_obj']} / {r['dev_n']} ({100 * r['dev_obj'] / r['dev_n']:.1f}%) | "
                 f"{r['dev_obj_shuf']} / {r['dev_n']} |")
    L += ["", "- **val loss**: cross-entropy per caption token on the 740 validation pictures (new pictures, mostly of concepts seen in "
              "training); the checkpoint of each run is the one with the lowest val loss.",
          "- **object named**: the generated caption contains the object name as a whole word (plural tolerant; synonyms do not count).",
          f"- With {r0['dev_n']} captions, a difference of about 14 captions (7 percentage points) between two settings is within the "
          "95% sampling range; the unseen-concept loss uses all pictures of the held-out concepts and is the steadier number.", ""]
    out = root / f"image_variants_{prefix.rstrip('_')}.md"
    out.write_text("\n".join(L))
    print("\n".join(L))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
