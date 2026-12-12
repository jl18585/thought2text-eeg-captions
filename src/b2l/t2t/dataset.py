"""CVPR2017 (Spampinato et al., 2017) dataset loading, auditing, CLIP caching, and Stage-3 filtering.

Follows Thought2Text (`abhijitmishra/Thought2Text/datautils.py`):
- EEG file: `eeg_55_95_std.pth` containing `{"dataset": [...], "labels": [...], "images": [...]}`.
- Split files: `block_splits_by_image_all.pth` (`subject=0`) and
  `block_splits_by_image_single.pth` (`subject=1..6`, indices relative to subject-filtered trials).
- Filtering: keep trials with `len_min <= eeg.size(1) <= len_max` (default `450 <= T <= 600`).
- Time slicing: `eeg[:, time_low:time_high]` (`20:460` -> `(1, 128, 440)`).
- Images: `<image_dir>/<synset>/<image_name>_sketch.JPEG` (Stage 1 & 2) or `.JPEG` (RGB reference).
- Captions: `<image_dir>/<synset>/<image_name>_caption.txt` (first line, stripping `<s>` and `</s>`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .constants import AUTHOR_ID2LABEL, build_id2label, synset_to_label


@dataclass
class RawCVPR2017:
    records: list[dict[str, Any]]
    labels: list[str]
    images: list[str]
    id2label: dict[int, str]
    subject: int
    # picture id of every record of the whole file, in file order (also when `records` holds one subject)
    all_image_ids: list[int] = field(default_factory=list)


def load_raw_cvpr2017(eeg_dataset_path: str | Path, subject: int = 0) -> RawCVPR2017:
    """Load `eeg_55_95_std.pth`, optionally filtering to a single subject (1..6)."""
    loaded = torch.load(eeg_dataset_path, map_location="cpu", weights_only=False)
    all_records = loaded["dataset"]
    images = list(loaded["images"])
    labels = list(loaded["labels"])
    id2label = build_id2label(all_records, images)
    if subject != 0:
        records = [r for r in all_records if int(r["subject"]) == int(subject)]
    else:
        records = list(all_records)
    return RawCVPR2017(
        records=records,
        labels=labels,
        images=images,
        id2label=id2label,
        subject=int(subject),
        all_image_ids=[int(r["image"]) for r in all_records],
    )


SINGLE_SPLIT_ALIGN = ("position", "picture")


def load_split_indices(
    raw: RawCVPR2017,
    splits_path: str | Path,
    split_name: str,
    split_num: int = 0,
    len_min: int = 450,
    len_max: int = 600,
    align: str = "position",
) -> tuple[list[int], int]:
    """Return `(kept_indices, dropped_by_length)` for `split_name` in `{'train', 'val', 'test'}`.

    `align` only matters when `raw` holds one subject (the single-subject split file):

    * `"position"` (authors' code): the indices of the split file are positions in that subject's record list.
    * `"picture"`: the indices are read as indices into the whole record file, which gives the pictures of the
      part; the subject's trials showing those pictures are returned (in the order of the split file). For the
      five subjects with a complete record list both readings select the same trials. For a subject with missing
      records (subject 1) the positional reading drifts onto other pictures; the picture reading does not, so
      every part stays inside the same part of the all-subject split.
    """
    if align not in SINGLE_SPLIT_ALIGN:
        raise ValueError(f"single_split_align must be one of {SINGLE_SPLIT_ALIGN}, got {align!r}")
    loaded = torch.load(splits_path, map_location="cpu", weights_only=False)
    raw_idx = [int(i) for i in loaded["splits"][int(split_num)][split_name]]
    if align == "picture" and int(raw.subject) != 0:
        if not raw.all_image_ids:
            raise ValueError("picture alignment needs RawCVPR2017.all_image_ids (use load_raw_cvpr2017)")
        pos_of_picture: dict[int, int] = {}
        for pos, rec in enumerate(raw.records):
            pos_of_picture.setdefault(int(rec["image"]), pos)
        pictures = [raw.all_image_ids[i] for i in raw_idx]
        raw_idx = [pos_of_picture[p] for p in pictures if p in pos_of_picture]   # a missing trial is simply absent
    kept: list[int] = []
    dropped = 0
    for i in raw_idx:
        t_len = int(raw.records[i]["eeg"].size(1))
        if len_min <= t_len <= len_max:
            kept.append(i)
        else:
            dropped += 1
    return kept, dropped


def resolve_image_path(image_dir: str | Path, image_name: str, variant: str = "sketch") -> Path:
    synset = image_name.split("_")[0]
    suffix = "_sketch.JPEG" if variant == "sketch" else ".JPEG"
    return Path(image_dir) / synset / f"{image_name}{suffix}"


def resolve_caption_path(image_dir: str | Path, image_name: str) -> Path:
    synset = image_name.split("_")[0]
    return Path(image_dir) / synset / f"{image_name}_caption.txt"


def read_caption(caption_path: str | Path) -> str:
    with open(caption_path, encoding="utf-8") as f:
        line = f.readline().strip()
    return line.replace("<s>", "").replace("</s>", "").strip()


def slice_eeg(eeg_tensor: torch.Tensor, time_low: int = 20, time_high: int = 460) -> torch.Tensor:
    """Slice raw `(C, T)` EEG tensor to `(1, C, time_high - time_low)` float32."""
    t_lo, t_hi = int(time_low), int(time_high)
    eeg = eeg_tensor.float()[:, t_lo:t_hi]
    if eeg.shape[1] != t_hi - t_lo:
        raise ValueError(f"Expected EEG slice width {t_hi - t_lo}, got shape {tuple(eeg.shape)}")
    return eeg.unsqueeze(0).contiguous()


def audit_cvpr2017(
    eeg_dataset_path: str | Path,
    splits_all_path: str | Path,
    image_dir: str | Path,
    splits_single_path: str | Path | None = None,
    split_num: int = 0,
    time_low: int = 20,
    time_high: int = 460,
    len_min: int = 450,
    len_max: int = 600,
) -> dict[str, Any]:
    """Verify CVPR2017 Thought2Text dataset integrity and report exact split/file statistics."""
    raw = load_raw_cvpr2017(eeg_dataset_path, subject=0)
    subjects = sorted({int(r["subject"]) for r in raw.records})
    channels = sorted({int(r["eeg"].size(0)) for r in raw.records})

    splits_all: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        kept, dropped = load_split_indices(raw, splits_all_path, split, split_num, len_min, len_max)
        splits_all[split] = {"kept": len(kept), "dropped_by_len": dropped}

    missing_sketch = 0
    missing_rgb = 0
    missing_caption = 0
    empty_caption = 0
    for img_name in raw.images:
        if not resolve_image_path(image_dir, img_name, "sketch").exists():
            missing_sketch += 1
        if not resolve_image_path(image_dir, img_name, "rgb").exists():
            missing_rgb += 1
        cap_p = resolve_caption_path(image_dir, img_name)
        if not cap_p.exists():
            missing_caption += 1
        elif not read_caption(cap_p):
            empty_caption += 1

    id2label_diffs = {
        str(k): {"derived": raw.id2label.get(k), "author_constant": AUTHOR_ID2LABEL.get(k)}
        for k in sorted(set(raw.id2label) | set(AUTHOR_ID2LABEL))
        if raw.id2label.get(k) != AUTHOR_ID2LABEL.get(k)
    }

    splits_single: dict[str, dict[str, int]] = {}
    splits_single_picture: dict[str, dict[str, int]] = {}
    if splits_single_path and Path(splits_single_path).exists():
        for sub in subjects:
            rsub = load_raw_cvpr2017(eeg_dataset_path, subject=sub)
            splits_single[f"subject-{sub}"] = {
                sp: len(load_split_indices(rsub, splits_single_path, sp, split_num, len_min, len_max)[0])
                for sp in ("train", "val", "test")
            }
            splits_single_picture[f"subject-{sub}"] = {
                sp: len(load_split_indices(rsub, splits_single_path, sp, split_num, len_min, len_max,
                                           align="picture")[0])
                for sp in ("train", "val", "test")
            }

    return {
        "n_total_records": len(raw.records),
        "n_unique_images": len(raw.images),
        "n_classes": len(raw.id2label),
        "subjects": subjects,
        "eeg_channels": channels,
        "slice_window": [int(time_low), int(time_high)],
        "length_filter": [int(len_min), int(len_max)],
        "splits_all": splits_all,
        "splits_single": splits_single,
        "splits_single_picture_aligned": splits_single_picture,
        "missing_files": {
            "sketch_jpeg": missing_sketch,
            "rgb_jpeg": missing_rgb,
            "caption_txt": missing_caption,
            "empty_caption": empty_caption,
        },
        "id2label_matches_author_constant": len(id2label_diffs) == 0,
        "id2label_diffs": id2label_diffs,
    }


def extract_or_load_clip_embeddings(
    image_names: list[str],
    image_dir: str | Path,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    image_variant: str = "sketch",
    cache_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    clip_model=None,
    processor=None,
) -> torch.Tensor:
    """Compute (or load cached) unnormalized CLIP `image_embeds` of shape `(len(image_names), D)`.

    Thought2Text uses `CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32")`
    and extracts `.image_embeds` (512-d, NOT L2-normalized) from `_sketch.JPEG` images.
    """
    cache_p = Path(cache_path) if cache_path else None
    if cache_p and cache_p.exists():
        blob = torch.load(cache_p, map_location="cpu", weights_only=False)
        if (
            blob.get("clip_model") == clip_model_name
            and blob.get("image_variant") == image_variant
            and blob.get("image_names") == list(image_names)
        ):
            return blob["embeddings"].float()

    if clip_model is None or processor is None:
        from transformers import AutoProcessor, CLIPVisionModelWithProjection

        if processor is None:
            processor = AutoProcessor.from_pretrained(clip_model_name)
        if clip_model is None:
            clip_model = CLIPVisionModelWithProjection.from_pretrained(clip_model_name)

    dev = torch.device(device)
    clip_model = clip_model.to(dev)
    clip_model.eval()
    clip_model.requires_grad_(False)

    all_embs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in tqdm(range(0, len(image_names), batch_size), desc=f"CLIP({image_variant})", leave=False):
            batch_names = image_names[start : start + batch_size]
            pil_imgs = [
                Image.open(resolve_image_path(image_dir, nm, image_variant)).convert("RGB") for nm in batch_names
            ]
            inputs = processor(images=pil_imgs, return_tensors="pt")
            pixels = inputs["pixel_values"].to(dev)
            out = clip_model(pixel_values=pixels)
            embs = out.image_embeds if hasattr(out, "image_embeds") else out
            all_embs.append(embs.detach().float().cpu())

    embeddings = torch.cat(all_embs, dim=0)
    if cache_p:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "clip_model": clip_model_name,
                "image_variant": image_variant,
                "image_names": list(image_names),
                "embeddings": embeddings,
            },
            cache_p,
        )
    return embeddings


class CVPR2017TrialDataset(Dataset):
    """Trial-level dataset returning EEG tensor, CLIP embedding (optional), label, caption, and metadata."""

    def __init__(
        self,
        raw: RawCVPR2017,
        indices: list[int],
        image_dir: str | Path,
        clip_embeddings: torch.Tensor | None = None,
        time_low: int = 20,
        time_high: int = 460,
        load_captions: bool = True,
    ):
        self.raw = raw
        self.indices = list(indices)
        self.image_dir = Path(image_dir)
        self.clip_embeddings = clip_embeddings
        self.time_low = int(time_low)
        self.time_high = int(time_high)
        self.load_captions = load_captions

        # Pre-cache captions for the <=2,000 unique images so training epochs do zero disk I/O.
        self._captions: dict[int, str] = {}
        if load_captions:
            seen_img_ids = {int(raw.records[i]["image"]) for i in self.indices}
            for img_id in seen_img_ids:
                img_name = raw.images[img_id]
                self._captions[img_id] = read_caption(resolve_caption_path(self.image_dir, img_name))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict[str, Any]:
        rec_idx = self.indices[pos]
        rec = self.raw.records[rec_idx]
        img_id = int(rec["image"])
        img_name = self.raw.images[img_id]
        label = int(rec["label"])
        label_string = synset_to_label(img_name)
        item: dict[str, Any] = {
            "record_idx": rec_idx,
            "subject": int(rec["subject"]),
            "image_id": img_id,
            "image_name": img_name,
            "image_path": str(resolve_image_path(self.image_dir, img_name, "rgb")),
            "eeg": slice_eeg(rec["eeg"], self.time_low, self.time_high),
            "label": label,
            "label_string": label_string,
        }
        if self.clip_embeddings is not None:
            item["clip_embed"] = self.clip_embeddings[img_id]
        if self.load_captions:
            item["caption"] = self._captions[img_id]
        return item


class PrecomputedEmbedDataset(Dataset):
    """Dataset of `(mm_embed, label_string, caption)` used for Stage 2 (CLIP) and Stage 3 (EEG)."""

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.rows[i]


def build_stage2_dataset(trial_ds: CVPR2017TrialDataset) -> PrecomputedEmbedDataset:
    if trial_ds.clip_embeddings is None:
        raise ValueError("Stage 2 requires `clip_embeddings` on trial_ds")
    rows = []
    for i in range(len(trial_ds)):
        item = trial_ds[i]
        rows.append(
            {
                "mm_embed": item["clip_embed"].float(),
                "label_string": item["label_string"],
                "caption": item["caption"],
                "label": item["label"],
                "image_id": item["image_id"],
            }
        )
    return PrecomputedEmbedDataset(rows)


def build_stage3_dataset(
    trial_ds: CVPR2017TrialDataset,
    eeg_encoder: torch.nn.Module,
    id2label: dict[int, str],
    device: torch.device,
    filter_correct_only: bool = True,
    encoder_eval_mode: bool = True,
    batch_size: int = 128,
) -> tuple[PrecomputedEmbedDataset, dict[str, Any]]:
    """Extract Stage-1 EEG embeddings and optionally filter to correctly classified trials.

    Reproduces Thought2Text's `Filter` class in `datautils.py:248-278`:
    - When `filter_correct_only=True`: keeps only trials where `id2label[argmax(cls_logits)] == label_string`.
    - When `encoder_eval_mode=False` (author quirk in `finetune_llm.py:166`): keeps `eeg_encoder` in
      `.train()` mode (BN + Dropout2d active) while extracting embeddings with `torch.no_grad()`.
    - When `encoder_eval_mode=True` (clean): runs `eeg_encoder.eval()`.
    """
    was_training = eeg_encoder.training
    eeg_encoder.train(not encoder_eval_mode)
    eeg_encoder.to(device)

    loader = DataLoader(trial_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    rows: list[dict[str, Any]] = []
    n_total = 0
    n_correct = 0

    with torch.no_grad():
        for batch in loader:
            eeg = batch["eeg"].to(device)
            mm_embeds, cls_logits = eeg_encoder(eeg)
            preds = cls_logits.argmax(dim=1).cpu().tolist()
            embs_cpu = mm_embeds.detach().float().cpu()
            for j, pred_id in enumerate(preds):
                n_total += 1
                gt_str = batch["label_string"][j]
                pred_str = id2label[int(pred_id)]
                is_ok = pred_str == gt_str
                if is_ok:
                    n_correct += 1
                if (not filter_correct_only) or is_ok:
                    rows.append(
                        {
                            "mm_embed": embs_cpu[j],
                            "label_string": gt_str,
                            "pred_label_string": pred_str,
                            "caption": batch["caption"][j],
                            "label": int(batch["label"][j]),
                            "image_id": int(batch["image_id"][j]),
                            "cls_correct": bool(is_ok),
                        }
                    )

    eeg_encoder.train(was_training)
    stats = {
        "n_total": n_total,
        "n_correct": n_correct,
        "cls_accuracy": (n_correct / n_total) if n_total else 0.0,
        "filter_correct_only": bool(filter_correct_only),
        "encoder_eval_mode": bool(encoder_eval_mode),
        "n_kept": len(rows),
        "kept_ratio": (len(rows) / n_total) if n_total else 0.0,
    }
    return PrecomputedEmbedDataset(rows), stats
