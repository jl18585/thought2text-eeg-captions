#!/usr/bin/env python
"""Step 0 of the EEG-alignment work: hand today's EEG vectors to a picture-vector adapter, without training.

    python scripts/diag_eeg_to_image_adapter.py --adapter-tag v3s_img_k16            # A100: about 20 minutes
    python scripts/diag_eeg_to_image_adapter.py --adapter-tag v3s_img_k16 --no-generate   # losses only, about 3 minutes

Validation pictures only; the test split is not read. Output: results/diag/<subject>/interface_<adapter tag>__eeg_<eeg tag>/
(table.md, variants.csv, val_captions.csv, summary.json). See src/b2l/diagnose_interface.py for the list of variants.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.diagnose_interface import run_interface_diagnosis  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage6_adapter.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--adapter-tag", required=True, help="stage-6 tag trained on picture vectors, e.g. v3s_img_k16")
    ap.add_argument("--no-generate", action="store_true", help="caption losses only, no generated captions")
    ap.add_argument("--eeg-runs", nargs="*", default=None, help="stage-4 run names to use instead of the selected runs of the EEG tag")
    ap.add_argument("--label", default=None, help="name of the output folder when --eeg-runs is given")
    args = ap.parse_args()
    return run_interface_diagnosis(load_config(args.config, args.set), args.adapter_tag, generate=not args.no_generate,
                                   eeg_runs=args.eeg_runs, label=args.label)


if __name__ == "__main__":
    sys.exit(main())
