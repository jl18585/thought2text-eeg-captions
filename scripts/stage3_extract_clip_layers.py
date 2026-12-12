#!/usr/bin/env python
"""Extract multi-layer CLIP ViT-L/14 visual representations (NVOL intermediate layers + optional 2x2 spatial grid)
and CLIP Text embeddings of reference captions in exact stage-1 manifest order.

Outputs ($B2L_ROOT/data/features/):
    clip_vitl14_l{L}_{train,test}.npy            (N, 1024) float32 mean-pooled patch tokens after block L
    clip_vitl14_l{L}_grid2x2_{train,test}.npy    (N, 4096) float32 2x2 quadrant-pooled patch tokens
    clip_vitl14_text_{train,test}.npy            (N, 768)  float32 CLIP text embeddings of captions
    plus matching *_files.txt and clip_vitl14_layers_meta.json.

Usage (A100 ~3 min):
    python scripts/stage3_extract_clip_layers.py --config configs/stage3_clip_layers.yaml
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from b2l.config import load_config  # noqa: E402
from b2l.data.captions import load_captions_checked  # noqa: E402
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


def _pool_grid2x2(patch_tokens: torch.Tensor) -> torch.Tensor:
    """(B, P, D) with P = G*G -> (B, 4*D) via 2x2 spatial average pooling."""
    b, p, d = patch_tokens.shape
    g = int(round(math.sqrt(p)))
    if g * g != p or g % 2 != 0:
        raise ValueError(f"Expected even square patch count for 2x2 grid pooling, got P={p}")
    grid = patch_tokens.view(b, g, g, d).permute(0, 3, 1, 2)  # (B, D, G, G)
    pooled = torch.nn.functional.adaptive_avg_pool2d(grid, (2, 2))  # (B, D, 2, 2)
    return pooled.permute(0, 2, 3, 1).reshape(b, 4 * d)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage3_clip_layers.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    C, P = cfg["clip_layers"], cfg["paths"]

    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    dev = torch.device(
        "cuda" if (C["device"] == "auto" and torch.cuda.is_available())
        else (C["device"] if C["device"] != "auto" else "cpu")
    )
    dtype = torch.float16 if (dev.type == "cuda" and C["dtype"] == "float16") else torch.float32
    model = CLIPModel.from_pretrained(C["model_name"]).to(dev, dtype).eval()
    proc = CLIPImageProcessor.from_pretrained(C["model_name"])
    layers = [int(l) for l in C["layers"]]
    grid_layers = [int(l) for l in (C.get("grid2x2_layers") or [])]
    all_layers = sorted(set(layers) | set(grid_layers))
    prefix = C["prefix"]
    n_blocks = int(model.vision_model.config.num_hidden_layers)
    for l in all_layers:
        if not (1 <= l <= n_blocks):
            raise ValueError(f"Layer {l} out of range 1..{n_blocks} for {C['model_name']}")

    print(f"[stage3_layers] {C['model_name']} on {dev} ({dtype}); layers={layers}, grid2x2={grid_layers}")
    out_dir = Path(P["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pdirs = {p: find_partition_dir(P["images_root"], p) for p in ("training_images", "test_images")}

    meta = {
        "model_name": C["model_name"],
        "layers": layers,
        "grid2x2_layers": grid_layers,
        "extract_text": bool(C.get("extract_text", True)),
        "captions_name": C.get("captions_name"),
        "normalized": False,
        "created": now_str(),
        "order": "stage-1 manifest feature_row",
        "files": {},
    }

    for part in ("train", "test"):
        man = pd.read_csv(Path(P["processed_dir"]) / f"manifest_{part}.csv").sort_values("feature_row").reset_index(drop=True)
        rels = man["img_relpath"].tolist()
        paths = [pdirs[r.split("/", 1)[0]].parent / r for r in rels]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")

        dl = torch.utils.data.DataLoader(
            _Images(paths, proc), batch_size=int(C["batch_size"]), num_workers=int(C["num_workers"]), shuffle=False
        )
        buf_mean = {l: [] for l in layers}
        buf_grid = {l: [] for l in grid_layers}
        buf_final = [] if C.get("extract_final_768", False) else None

        with torch.no_grad():
            for px in tqdm(dl, desc=f"CLIP layers ({part})"):
                out = model.vision_model(pixel_values=px.to(dev, dtype), output_hidden_states=True)
                hs = out.hidden_states  # tuple of length n_blocks + 1; hs[l] = output after block l
                for l in layers:
                    patches = hs[l][:, 1:, :].float()  # exclude CLS token, mean over spatial patches
                    buf_mean[l].append(patches.mean(dim=1).cpu())
                for l in grid_layers:
                    patches = hs[l][:, 1:, :].float()
                    buf_grid[l].append(_pool_grid2x2(patches).cpu())
                if buf_final is not None:
                    buf_final.append(model.visual_projection(out.pooler_output).float().cpu())

        def _save_feat(feat_name: str, arr: np.ndarray) -> None:
            assert arr.shape[0] == len(man) and np.isfinite(arr).all(), f"Bad array for {feat_name}: {arr.shape}"
            np.save(out_dir / f"{feat_name}_{part}.npy", arr.astype(np.float32))
            (out_dir / f"{feat_name}_{part}_files.txt").write_text("\n".join(rels) + "\n")
            meta["files"][f"{feat_name}_{part}"] = {
                "shape": list(arr.shape),
                "mean_norm": float(np.linalg.norm(arr, axis=1).mean()),
            }
            print(f"[stage3_layers] {feat_name}_{part}: {arr.shape}")

        for l in layers:
            _save_feat(f"{prefix}_l{l}", torch.cat(buf_mean[l]).numpy())
        for l in grid_layers:
            _save_feat(f"{prefix}_l{l}_grid2x2", torch.cat(buf_grid[l]).numpy())
        if buf_final is not None:
            _save_feat(prefix, torch.cat(buf_final).numpy())

        if C.get("extract_text", True):
            cap_cfg = {**cfg, "captions": {**cfg.get("captions", {}), "name": C["captions_name"]}}
            caps = load_captions_checked(cap_cfg, part, man)
            tok = CLIPTokenizer.from_pretrained(C["model_name"])
            t_buf = []
            bs = int(C["batch_size"]) * 2
            with torch.no_grad():
                for i in tqdm(range(0, len(caps), bs), desc=f"CLIP text ({part})"):
                    enc = tok(caps[i : i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
                    tout = model.text_model(**enc).pooler_output
                    t_buf.append(model.text_projection(tout).float().cpu())
            _save_feat(f"{prefix}_text", torch.cat(t_buf).numpy())

    save_json(meta, out_dir / f"{prefix}_layers_meta.json")
    print(f"[stage3_layers] done -> {out_dir / f'{prefix}_layers_meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
