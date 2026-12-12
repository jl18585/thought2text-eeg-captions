#!/usr/bin/env bash
# Builds the talk deck from the notebook's exports in ../materials.
#   npm install            (once: pptxgenjs, jszip)
#   pip install pillow matplotlib numpy
#   ./make.sh
# Slots for dataset photographs and sketches stay as labelled frames unless ../materials/images/ holds them
# (the notebook writes them when it runs with access to the Thought2Text data; they are not in this repository).
set -e
cd "$(dirname "$0")"
MAT="${T2T_MATERIALS:-../materials}"
OUT="${1:-Thought2Text_EEG_Captions_Talk.pptx}"
python3 make_slide_figs.py "$MAT"      # slide-sized Stage 1 figures from sample476_arrays.npz
python3 prep_materials.py "$MAT"       # small JSON files + picture sizes the builder reads
T2T_MATERIALS="$MAT" node build_deck.js
python3 postprocess.py raw.pptx "$OUT" # dot-and-whisker chart with the 95% intervals of Table II
rm -f raw.pptx
echo "wrote $OUT"
