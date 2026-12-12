#!/usr/bin/env python
"""Fetch the Thought2Text authors' processed CVPR2017 data from their Google Drive folder.

Only the files this pipeline reads are downloaded:
    block/eeg_55_95_std.pth, block/block_splits_by_image_{all,single}.pth,
    images/<synset>/<image>_sketch.JPEG, images/<synset>/<image>_caption.txt   (+ <image>.JPEG with --rgb)
The Drive folder also holds three more 1.5-3 GB EEG files and about five spectrogram pictures per image; fetching
everything one request at a time (what `gdown <folder>` does) takes hours. Here the folder is listed once and the
needed files are downloaded by a few workers. Files already on disk are kept, so the script can be re-run.

    python scripts/setup/t2t_fetch_drive.py --out $B2L_ROOT/data/raw/thought2text [--workers 8] [--rgb] [--list-only]
"""
from __future__ import annotations

import argparse
import inspect
import re
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FOLDER_URL = "https://drive.google.com/drive/folders/1XqV6MMl28iYXkQBMEFHfEXllGmCbqpOu"
BLOCK_FILES = {"eeg_55_95_std.pth", "block_splits_by_image_all.pth", "block_splits_by_image_single.pth"}


def wanted(rel_path: str, rgb: bool = False) -> bool:
    """rel_path: path inside the Drive folder, with '/' separators."""
    parts = rel_path.replace("\\", "/").strip("/").split("/")
    name = parts[-1]
    if "block" in parts[:-1]:
        return name in BLOCK_FILES
    if "images" in parts[:-1]:
        if name.endswith("_sketch.JPEG") or name.endswith("_caption.txt"):
            return True
        return bool(rgb and re.fullmatch(r"n\d+_\d+\.JPEG", name))
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rgb", action="store_true", help="also fetch the original RGB pictures")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--retries", type=int, default=4)
    a = ap.parse_args()
    import gdown

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    listing = gdown.download_folder(url=FOLDER_URL, output=str(out), quiet=True, skip_download=True)
    todo = []
    for f in listing:
        rel = str(getattr(f, "path", "")).replace("\\", "/")
        if wanted(rel, a.rgb):
            todo.append((f.id, rel, out / rel))
    n_img = sum(1 for _, r, _ in todo if r.endswith("_sketch.JPEG"))
    n_cap = sum(1 for _, r, _ in todo if r.endswith("_caption.txt"))
    print(f"[fetch] folder listed in {time.time() - t0:.0f}s: {len(listing)} files, {len(todo)} needed "
          f"({n_img} sketches, {n_cap} captions, {sum(1 for _, r, _ in todo if '/block/' in '/' + r)} block files)", flush=True)
    if a.list_only:
        return 0

    # Google Drive refuses these downloads without the cookies of an earlier response (seen on the cluster:
    # every cookie-less request failed, the same file with gdown's cookie file worked). gdown rewrites its
    # cookie file after every response, so each worker gets its own copy instead of sharing one file.
    default_cookies = Path.home() / ".cache" / "gdown" / "cookies.txt"
    cookie_dir = Path(tempfile.mkdtemp(prefix="t2t_gdown_cookies_"))
    per_thread = threading.local()
    has_cookie_arg = "cookies_file" in inspect.signature(gdown.download).parameters

    def cookie_kwargs() -> dict:
        if not has_cookie_arg:
            return {}
        if not hasattr(per_thread, "path"):
            per_thread.path = cookie_dir / f"cookies_{threading.get_ident()}.txt"
            if default_cookies.exists():
                shutil.copyfile(default_cookies, per_thread.path)
        return {"cookies_file": str(per_thread.path)}

    def one(item, retries: int | None = None) -> tuple[str, str]:
        fid, rel, dst = item
        if dst.exists() and dst.stat().st_size > 0:
            return rel, "kept"
        dst.parent.mkdir(parents=True, exist_ok=True)
        err = ""
        for k in range(a.retries if retries is None else retries):
            try:
                got = gdown.download(id=fid, output=str(dst), quiet=True, use_cookies=True, **cookie_kwargs())
                if got and dst.exists() and dst.stat().st_size > 0:
                    return rel, "downloaded"
                err = "empty result"
            except Exception as exc:  # noqa: BLE001 - report and retry
                err = f"{type(exc).__name__}: {' '.join(str(exc).split())[:160]}"
            time.sleep(2.0 * (k + 1))
        return rel, f"FAILED ({err})"

    counts: dict[str, int] = {}
    failed: list[str] = []
    big = [x for x in todo if x[1].endswith(".pth")]
    small = [x for x in todo if not x[1].endswith(".pth")]
    for item in big:                                                    # large files one after another
        rel, st = one(item)
        counts[st.split(" ")[0]] = counts.get(st.split(" ")[0], 0) + 1
        print(f"[fetch] {rel}: {st}", flush=True)
        if st.startswith("FAILED"):
            failed.append(rel)
    by_rel = {x[1]: x for x in small}
    retry: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(one, item, 2) for item in small]
        for i, fu in enumerate(as_completed(futs), 1):
            rel, st = fu.result()
            if st.startswith("FAILED"):
                retry.append(rel)
                if len(retry) <= 5:
                    print(f"[fetch] {rel}: {st} (will retry)", flush=True)
            else:
                counts[st] = counts.get(st, 0) + 1
            if i % 250 == 0 or i == len(futs):
                print(f"[fetch] {i}/{len(futs)} small files | {counts} | to retry {len(retry)} | {time.time() - t0:.0f}s",
                      flush=True)
    if retry:                                                           # second pass, one file at a time
        print(f"[fetch] retrying {len(retry)} files one at a time", flush=True)
        for i, rel in enumerate(sorted(retry), 1):
            _, st = one(by_rel[rel])
            counts[st.split(" ")[0]] = counts.get(st.split(" ")[0], 0) + 1
            if st.startswith("FAILED"):
                failed.append(rel)
                if len(failed) <= 20:
                    print(f"[fetch] {rel}: {st}", flush=True)
            if i % 100 == 0 or i == len(retry):
                print(f"[fetch] retry {i}/{len(retry)} | {counts} | {time.time() - t0:.0f}s", flush=True)
    shutil.rmtree(cookie_dir, ignore_errors=True)
    print(f"[fetch] done in {time.time() - t0:.0f}s: {counts}; {len(failed)} failed", flush=True)
    if failed:
        print("[fetch] re-run the same command to retry the failed files (finished files are kept).", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
