#!/usr/bin/env python
"""Check the RGB pictures used by the paired scorer against the dataset and the control files.

* every dataset picture: RGB file present and decodable, sketch file present, same stem (`<name>.JPEG` /
  `<name>_sketch.JPEG` in the same synset directory)
* every row of the control files: target and foil RGB present, `image_path` equals the path built from
  `image_id`, foil is a different picture of the same class
* pairing coverage from the `.meta.json` next to each control file
* whether the earlier 40-trial control files are reproduced inside the full files (same captions)

    python scripts/t2t_kd_rgb_audit.py --split val --controls <A_stage3.jsonl> <B_stage3.jsonl> ... --out rgb_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from b2l.config import load_config  # noqa: E402
from b2l.t2t.dataset import load_raw_cvpr2017, load_split_indices, resolve_image_path  # noqa: E402


def check_picture(path: Path) -> str:
    if not path.is_file():
        return "file not on disk"
    try:
        with Image.open(path) as im:
            im.convert("RGB").load()
    except Exception as exc:  # noqa: BLE001
        return f"cannot decode ({type(exc).__name__})"
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/t2t/stage1_clean.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--controls", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = load_config(args.config)["data"]
    raw = load_raw_cvpr2017(d["eeg_dataset"], subject=0)
    out = {"image_dir": d["image_dir"], "dataset_pictures": len(raw.images), "splits": {}}

    status = {}
    for i, name in enumerate(raw.images):
        rgb, sk = resolve_image_path(d["image_dir"], name, "rgb"), resolve_image_path(d["image_dir"], name, "sketch")
        status[i] = {"rgb": check_picture(rgb), "sketch": "ok" if sk.is_file() else "file not on disk",
                     "same_dir": rgb.parent == sk.parent, "stem_ok": sk.name == rgb.stem + "_sketch.JPEG"}
    out["all_pictures"] = {"rgb": dict(Counter(s["rgb"] for s in status.values())),
                           "sketch": dict(Counter(s["sketch"] for s in status.values())),
                           "rgb_and_sketch_paired": sum(s["rgb"] == "ok" and s["sketch"] == "ok" and s["same_dir"] and s["stem_ok"]
                                                        for s in status.values())}
    for split in ("train", "val", "test"):
        idx, _ = load_split_indices(raw, d["splits_all_path"], split, d["split_num"], d["len_min"], d["len_max"])
        ids = sorted({int(raw.records[i]["image"]) for i in idx})
        out["splits"][split] = {"trials": len(idx), "unique_pictures": len(ids),
                                "rgb_ok": sum(status[i]["rgb"] == "ok" for i in ids),
                                "missing": {raw.images[i]: status[i]["rgb"] for i in ids if status[i]["rgb"] != "ok"}}

    files = []
    for path in map(Path, args.controls):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        bad = Counter()
        for r in rows:
            want = str(resolve_image_path(d["image_dir"], raw.images[int(r["image_id"])], "rgb"))
            foil = str(resolve_image_path(d["image_dir"], raw.images[int(r["foil_id"])], "rgb"))
            if r["image_path"] != want or r["foil_path"] != foil:
                bad["path does not match image_id"] += 1
            if status[int(r["image_id"])]["rgb"] != "ok":
                bad["target RGB " + status[int(r["image_id"])]["rgb"]] += 1
            if status[int(r["foil_id"])]["rgb"] != "ok":
                bad["foil RGB " + status[int(r["foil_id"])]["rgb"]] += 1
            if r["foil_id"] == r["image_id"] or raw.images[int(r["foil_id"])].split("_")[0] != raw.images[int(r["image_id"])].split("_")[0]:
                bad["foil is not another picture of the same class"] += 1
            if r["donor_id"] == r["image_id"]:
                bad["donor is the same picture"] += 1
        entry = {"file": str(path), "rows": len(rows), "unique_targets": len({r["image_id"] for r in rows}),
                 "unique_foils": len({r["foil_id"] for r in rows}), "problems": dict(bad)}
        meta = path.with_suffix(".meta.json")
        if meta.is_file():
            entry["meta"] = json.loads(meta.read_text())
        small = path.with_name(path.name.replace("_full_", "_limit40_"))
        if small != path and small.is_file():
            full = {r["record_idx"]: r for r in rows}
            old = [json.loads(l) for l in small.read_text().splitlines()]
            keys = [k for k in ("matched", "swapped", "standard") if k in old[0]]
            entry["limit40_reproduced"] = {
                "rows": len(old), "rows_found_in_full": sum(o["record_idx"] in full for o in old),
                **{k: sum(o["record_idx"] in full and full[o["record_idx"]][k] == o[k] for o in old) for k in keys}}
        files.append(entry)
    out["control_files"] = files
    if files:
        m = files[0].get("meta", {})
        out.update({k: m.get(k) for k in ("candidates", "eligible", "selected")})
        scored = files[0]
        sp = out["splits"][args.split]
        out["summary"] = (f"{sp['rgb_ok']} of {sp['unique_pictures']} {args.split} pictures have a decodable RGB file; "
                          f"scored {scored['rows']} of {sp['trials']} {args.split} trials "
                          f"({scored['unique_targets']} target pictures); problems: {scored['problems'] or 'none'}")
        out["same_rows_in_all_files"] = len({(f["rows"], f["unique_targets"], f["unique_foils"]) for f in files}) == 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in out.items() if k != "control_files"}, indent=2)[:3000])
    for f in files:
        print(f["file"].split("/t2t/")[-1][:40], f["rows"], f["unique_targets"], f["problems"], f.get("limit40_reproduced"))


if __name__ == "__main__":
    main()
