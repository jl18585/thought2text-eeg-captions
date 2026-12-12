#!/usr/bin/env python
"""Stage 3 (part 2/2) — one English reference caption per image, in stage-1 manifest order.

The captioning model sees the picture together with the dataset's own object name, so the caption names the
right object and the attributes (color, material, shape, surroundings) come from the picture.

Outputs ($B2L_ROOT/data/captions/):
    <name>_train.csv / <name>_test.csv   cond_idx, img_relpath, concept, caption, source, mentions_concept
    <name>_{part}_raw.jsonl              raw model output per image (also the resume file)
    <name>_meta.json                     model, prompt, decoding settings, quality summary

Usage (GPU; about half an hour on one A100 for 16,740 images):
    python scripts/stage3_make_captions.py --config configs/stage3_captions.yaml
    python scripts/stage3_make_captions.py --limit 8        # trial: 8 evenly spaced images per part, printed
    python scripts/stage3_make_captions.py --config configs/stage3_captions_simple.yaml     # short captions (second set)
    python scripts/stage3_make_captions.py --template       # no model: "A photo of a <object>." (smoke test / fallback)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from b2l.caption_utils import (CAPTION_PROMPTS, caption_prompt, caption_stats, fix_leading_article,  # noqa: E402
                               mentions_concept, needs_shorter, pick_shorter, postprocess_caption, template_caption)
from b2l.config import load_config  # noqa: E402
from b2l.data.captions import CAPTION_COLUMNS, caption_paths  # noqa: E402
from b2l.data.things_eeg2 import find_partition_dir  # noqa: E402
from b2l.utils import git_info, now_str, save_json  # noqa: E402


def _write_csv(path: Path, man: pd.DataFrame, captions: list[str], sources: list[str]) -> pd.DataFrame:
    df = pd.DataFrame({
        "cond_idx": man["cond_idx"].to_numpy(), "img_relpath": man["img_relpath"].to_numpy(),
        "concept": man["concept_name"].to_numpy(), "caption": captions, "source": sources,
        "mentions_concept": [int(mentions_concept(c, k)) for c, k in zip(captions, man["concept_name"])],
    })[CAPTION_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


class _VLM:
    def __init__(self, C: dict):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        from b2l.hf_utils import from_pretrained_dtype, pick_device, torch_dtype

        self.torch = torch
        self.dev = pick_device(C["device"])
        self.dtype = torch_dtype(C["dtype"]) if self.dev.type == "cuda" else torch.float32
        self.model = from_pretrained_dtype(Qwen2_5_VLForConditionalGeneration, C["model_name"], self.dtype).to(self.dev).eval()
        self.proc = AutoProcessor.from_pretrained(C["model_name"])
        self.proc.tokenizer.padding_side = "left"          # batched generation with a decoder-only model
        self.max_new = int(C["max_new_tokens"])
        self.style = C.get("style", "detailed")
        print(f"[captions] {C['model_name']} on {self.dev} ({self.dtype})", flush=True)

    def prompt_text(self, concept: str, style: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": caption_prompt(concept, style)}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def caption(self, images: list, concepts: list[str], style: str | None = None) -> list[str]:
        torch = self.torch
        texts = [self.prompt_text(c, style or self.style) for c in concepts]
        inputs = self.proc(text=texts, images=list(images), padding=True, return_tensors="pt").to(self.dev)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new, do_sample=False, repetition_penalty=1.0)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.proc.batch_decode(new, skip_special_tokens=True)


def _dataset(paths, idxs, size):
    import torch
    from PIL import Image

    class _Imgs(torch.utils.data.Dataset):
        def __len__(self):
            return len(idxs)

        def __getitem__(self, k):
            i = int(idxs[k])
            img = Image.open(paths[i]).convert("RGB")
            if max(img.size) > size:
                img.thumbnail((size, size), Image.BICUBIC)
            return i, img

    return _Imgs()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage3_captions.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--parts", nargs="*", default=["test", "train"])
    ap.add_argument("--limit", type=int, default=0, help="trial run on this many evenly spaced images per part")
    ap.add_argument("--also", type=int, nargs="*", default=[], help="with --limit: also caption these training cond_idx")
    ap.add_argument("--fresh", action="store_true", help="discard earlier raw outputs of this caption set (after a prompt change)")
    ap.add_argument("--template", action="store_true", help="write template captions without a model")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    C, P = cfg["captions"], cfg["paths"]
    out_dir = Path(P["captions_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    name = C["name"]

    mans = {}
    for part in args.parts:
        mans[part] = pd.read_csv(Path(P["processed_dir"]) / f"manifest_{part}.csv").sort_values("cond_idx").reset_index(drop=True)

    meta = {"name": name, "created": now_str(), "git": git_info(), "order": "stage-1 manifest cond_idx"}
    if args.template:
        meta.update({"model_name": None, "method": "template: 'A photo of a <object>.'"})
        for part, man in mans.items():
            caps = [template_caption(c) for c in man["concept_name"]]
            _write_csv(caption_paths(out_dir, name, part), man, caps, ["template"] * len(caps))
            meta[part] = caption_stats(caps, man["concept_name"].tolist())
            print(f"[captions] {part}: {len(caps)} template captions")
        save_json(meta, out_dir / f"{name}_meta.json")
        return 0

    import torch

    vlm = None                                               # loaded only if some image still needs a caption
    R = C.get("retry") or {}
    retry_over, retry_style = int(R.get("over_words", 0)), R.get("style", "simple_retry")
    pdirs = {p: find_partition_dir(P["images_root"], p) for p in ("training_images", "test_images")}
    meta.update({"model_name": C["model_name"], "method": "vision-language model, object name given in the prompt",
                 "style": C.get("style", "detailed"), "prompt": CAPTION_PROMPTS[C.get("style", "detailed")], "image_size": C["image_size"], "max_new_tokens": C["max_new_tokens"],
                 "decoding": "greedy", "dtype": C["dtype"], "torch": torch.__version__,
                 "postprocess": "first line, quotes stripped, terminal punctuation, leading A/An corrected"})
    if retry_over:
        meta["retry"] = {"when": f"more than {retry_over} words or a comma", "prompt": CAPTION_PROMPTS[retry_style],
                         "rule": "second attempt kept only if it is shorter (and at least 3 words)"}

    for part, man in mans.items():
        n = len(man)
        rels, concepts = man["img_relpath"].tolist(), man["concept_name"].tolist()
        paths = [pdirs[r.split("/", 1)[0]].parent / r for r in rels]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")

        raw_path = out_dir / f"{name}_{part}_raw.jsonl"
        raw: dict[int, str] = {}
        first_try: dict[int, str] = {}                       # pictures that were asked a second time
        if args.limit:
            todo = np.unique(np.linspace(0, n - 1, min(args.limit, n)).astype(int))
            if part == "train" and args.also:
                todo = np.unique(np.concatenate([todo, np.asarray([i for i in args.also if 0 <= i < n], dtype=int)]))
        else:
            if raw_path.exists() and args.fresh:
                raw_path.rename(raw_path.with_suffix(".jsonl.old"))
                print(f"[captions] {part}: earlier raw outputs moved to {raw_path.name}.old", flush=True)
            if raw_path.exists():
                for line in raw_path.read_text().splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        if rels[rec["i"]] == rec["img_relpath"]:
                            raw[rec["i"]] = rec["raw"]
                            if "raw_first" in rec:
                                first_try[rec["i"]] = rec["raw_first"]
            todo = np.array([i for i in range(n) if i not in raw], dtype=int)
            print(f"[captions] {part}: {n} images, {len(raw)} already done, {len(todo)} to do", flush=True)

        if len(todo):
            vlm = vlm or _VLM(C)
            dl = torch.utils.data.DataLoader(_dataset(paths, todo, int(C["image_size"])), batch_size=int(C["batch_size"]),
                                             num_workers=int(C["num_workers"]), shuffle=False,
                                             collate_fn=lambda b: tuple(zip(*b)))
            t0, done, pending = time.time(), 0, []
            f = None if args.limit else open(raw_path, "a")
            for bi, (idx, imgs) in enumerate(dl):
                outs = vlm.caption(list(imgs), [concepts[i] for i in idx])
                firsts = [None] * len(outs)
                if retry_over:                               # long or comma-separated captions: ask once more, shorter
                    again = [k for k, o in enumerate(outs) if needs_shorter(postprocess_caption(o), retry_over)]
                    if again:
                        second = vlm.caption([imgs[k] for k in again], [concepts[idx[k]] for k in again], retry_style)
                        for k, o2 in zip(again, second):
                            firsts[k] = outs[k]
                            outs[k] = pick_shorter(outs[k].strip(), o2.strip())
                for i, o, o1 in zip(idx, outs, firsts):
                    raw[int(i)] = o
                    rec = {"i": int(i), "img_relpath": rels[i], "raw": o}
                    if o1 is not None:
                        rec["raw_first"] = o1
                        first_try[int(i)] = o1
                    pending.append(json.dumps(rec, ensure_ascii=False))
                done += len(idx)
                if f is not None and ((bi + 1) % int(C["flush_every"]) == 0 or done == len(todo)):
                    f.write("\n".join(pending) + "\n")
                    f.flush()
                    pending = []
                if bi % 20 == 0 or done == len(todo):
                    rate = done / max(1e-6, time.time() - t0)
                    print(f"[captions] {part}: {done}/{len(todo)}  {rate:.1f} img/s  eta {(len(todo) - done) / max(rate, 1e-6) / 60:.1f} min"
                          f"  | {concepts[idx[0]]}: {postprocess_caption(outs[0])}", flush=True)
            if f is not None:
                f.close()

        if args.limit:
            print(f"\n[captions] trial, {part}:")
            for i in todo:
                note = f"   [first: {postprocess_caption(first_try[int(i)])}]" if int(i) in first_try else ""
                print(f"  #{i} {rels[i]}\n      -> {postprocess_caption(raw[int(i)])}{note}")
            continue

        caps, src, n_article = [], [], 0
        for i in range(n):
            c = postprocess_caption(raw[i])
            if len(c.split()) < 3:                           # empty or broken output -> template, flagged
                c, s = template_caption(concepts[i]), "template"
            else:
                s = "vlm"
                fixed = fix_leading_article(c)               # "An fluffy cloud" -> "A fluffy cloud"
                n_article += int(fixed != c)
                c = fixed
            caps.append(c)
            src.append(s)
        df = _write_csv(caption_paths(out_dir, name, part), man, caps, src)
        st = caption_stats(caps, concepts)
        st["n_template_fallback"] = int((df["source"] == "template").sum())
        st["n_without_object_name"] = int((df["mentions_concept"] == 0).sum())
        st["n_leading_article_fixed"] = n_article
        if retry_over:
            st["n_asked_twice"] = len(first_try)
            st["n_second_try_kept"] = sum(1 for i, o1 in first_try.items() if raw[i].strip() != o1.strip())
            st["n_still_over_limit"] = sum(1 for c in caps if needs_shorter(c, retry_over))
        meta[part] = st
        print(f"[captions] {part}: {st}", flush=True)

    if not args.limit:
        old = out_dir / f"{name}_meta.json"
        if old.exists():                                     # keep the summary of a part that was not redone
            prev = json.loads(old.read_text())
            for part in ("train", "test"):
                if part not in meta and part in prev:
                    meta[part] = prev[part]
        save_json(meta, old)
    return 0


if __name__ == "__main__":
    sys.exit(main())
