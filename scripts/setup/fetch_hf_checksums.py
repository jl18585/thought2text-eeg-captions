#!/usr/bin/env python
"""Record the SHA-256 that Hugging Face lists for our files, so stage 1 can verify the downloads.

    python scripts/setup/fetch_hf_checksums.py --subject sub-01
"""
import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "LidongYang/EEG_Image_decode"


def lfs_sha(entry):
    lfs = getattr(entry, "lfs", None)
    if lfs is None:
        return None
    return lfs["sha256"] if isinstance(lfs, dict) else getattr(lfs, "sha256", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=os.environ.get("B2L_SUBJECT", "sub-01"))
    ap.add_argument("--out-dir", default=os.path.join(os.environ["B2L_ROOT"], "data/raw/things-eeg2"))
    args = ap.parse_args()

    api = HfApi()
    out = {}
    for e in api.list_repo_tree(REPO_ID, path_in_repo=f"Preprocessed_data_250Hz/{args.subject}",
                                repo_type="dataset", expand=True):
        if lfs_sha(e):
            out[Path(e.path).name] = lfs_sha(e)
    for e in api.get_paths_info(REPO_ID, ["images_set.tar.gz"], repo_type="dataset", expand=True):
        if lfs_sha(e):
            out[Path(e.path).name] = lfs_sha(e)

    path = Path(args.out_dir) / f"checksums_{args.subject}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
