#!/usr/bin/env python
"""Stage 3 (part 1/2) — 768-d CLIP image features, written in exactly the stage-1 manifest order.

Image captions (part 2/2) are prepared separately (Qiheng) and are not needed for stage 4.

Outputs ($B2L_ROOT/data/features/):
    clip_vitl14_train.npy  (16540 x 768, float32, NOT normalized)
    clip_vitl14_train_files.txt  (row i = img_relpath of manifest row i)
    clip_vitl14_test.npy / clip_vitl14_test_files.txt
    clip_vitl14_meta.json

Usage (GPU recommended, ~2 min on A100; CPU works but is slow):
    python scripts/stage3_extract_clip.py --config configs/stage3_clip.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from b2l.config import load_config  # noqa: E402
from b2l.data.things_eeg2 import find_partition_dir  # noqa: E402
from b2l.utils import now_str, save_json  # noqa: E402


class _Images(torch.utils.data.Dataset):
    def __init__(self, paths, processor):
        self.paths, self.processor = paths, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage3_clip.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    C, P = cfg["clip"], cfg["paths"]

    from transformers import CLIPImageProcessor, CLIPModel

    dev = torch.device("cuda" if (C["device"] == "auto" and torch.cuda.is_available()) else
                       (C["device"] if C["device"] != "auto" else "cpu"))
    dtype = torch.float16 if (dev.type == "cuda" and C["dtype"] == "float16") else torch.float32
    model = CLIPModel.from_pretrained(C["model_name"]).to(dev, dtype).eval()
    proc = CLIPImageProcessor.from_pretrained(C["model_name"])
    print(f"[stage3] {C['model_name']} on {dev} ({dtype}); projection dim {model.config.projection_dim}")

    out_dir = Path(P["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pdirs = {p: find_partition_dir(P["images_root"], p) for p in ("training_images", "test_images")}

    meta = {"model_name": C["model_name"], "projection_dim": model.config.projection_dim,
            "normalized": False, "created": now_str(), "order": "stage-1 manifest feature_row"}
    for part in ("train", "test"):
        man = pd.read_csv(Path(P["processed_dir"]) / f"manifest_{part}.csv").sort_values("feature_row")
        rels = man["img_relpath"].tolist()
        paths = [pdirs[r.split("/", 1)[0]].parent / r for r in rels]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")
        dl = torch.utils.data.DataLoader(_Images(paths, proc), batch_size=C["batch_size"],
                                         num_workers=C["num_workers"], shuffle=False)
        feats = []
        with torch.no_grad():
            for px in tqdm(dl, desc=f"CLIP {part}"):
                # explicit = get_image_features(): pooled CLS token -> visual projection (768-d);
                # written out so it behaves the same across transformers versions
                pooled = model.vision_model(pixel_values=px.to(dev, dtype)).pooler_output
                feats.append(model.visual_projection(pooled).float().cpu())
        feats = torch.cat(feats).numpy().astype(np.float32)
        assert feats.shape == (len(rels), model.config.projection_dim), feats.shape
        assert np.isfinite(feats).all()
        name = C["feature_name"]
        np.save(out_dir / f"{name}_{part}.npy", feats)
        (out_dir / f"{name}_{part}_files.txt").write_text("\n".join(rels) + "\n")
        meta[part] = {"n": len(rels), "shape": list(feats.shape),
                      "mean_norm": float(np.linalg.norm(feats, axis=1).mean())}
        print(f"[stage3] {part}: {feats.shape} -> {out_dir / f'{name}_{part}.npy'}")
    save_json(meta, out_dir / f"{C['feature_name']}_meta.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
