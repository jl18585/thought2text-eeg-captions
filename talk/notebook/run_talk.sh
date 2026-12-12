#!/usr/bin/env bash
# Runs t2t_talk_materials.ipynb where the Thought2Text data and the Stage 1 checkpoints are available
# (for the authors: an NYU burst OOD Code Server session).
# Writes only under this directory. Data, checkpoints and results are read, never written.
#
#   nohup bash run_talk.sh setup run > driver.log 2>&1 &
#
# Environment (all optional):
#   B2L_ROOT   project data root              default /scratch/$USER/b2l
#   T2T_REPO   clone of this repository       default: the clone this script sits in
#   T2T_REF    commit that holds the results  default HEAD
#   T2T_VENV   Python environment with jupyter, nbconvert, torch, pandas, matplotlib
set -uo pipefail
WORK="$(cd "$(dirname "$0")" && pwd)"
ROOT="${B2L_ROOT:-/scratch/$USER/b2l}"
SRC="${T2T_REPO:-$(git -C "$WORK" rev-parse --show-toplevel)}"
REF="${T2T_REF:-HEAD}"
VENV="${T2T_VENV:-}"
PY="${VENV:+$VENV/bin/}python"
JUPYTER="${VENV:+$VENV/bin/}jupyter"
NB=t2t_talk_materials.ipynb
STATUS="$WORK/STATUS"
mkdir -p "$WORK/logs"
say() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

step_setup() {
  echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset} partition=${SLURM_JOB_PARTITION:-unset}"
  free -m | head -2; nproc
  git -C "$SRC" show "$REF:results/t2t_kd/seed42/summary_table.md" | head -3 || return 1
  "$PY" - <<'PY' || return 1
import nbconvert, nbclient, ipykernel, matplotlib, pandas, numpy, torch, sys
print('python ok', sys.prefix, '| torch', torch.__version__, '| pandas', pandas.__version__, '| matplotlib', matplotlib.__version__)
PY
  ls -la "$ROOT/data/raw/thought2text/block/eeg_55_95_std.pth" \
         "$ROOT/checkpoints/t2t/stage1/channelnet_author_seed42/best.pt" \
         "$ROOT/data/processed/thought2text/clip_vitb32_sketch.pt"
}

step_run() {
  cd "$WORK" || return 1
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  rm -rf "$WORK/talk_materials" "$WORK/talk_materials.zip"
  T2T_REPO="$SRC" T2T_REF="$REF" T2T_OUT="$WORK/talk_materials" B2L_ROOT="$ROOT" \
    "$JUPYTER" nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
    --output t2t_talk_materials_executed.ipynb "$NB" || return 1
  ls -la "$WORK/talk_materials"
  [ -f "$WORK/talk_materials/sample476_stage1_stats.json" ] && cat "$WORK/talk_materials/sample476_stage1_stats.json"
  true
}

for s in "$@"; do
  say "START $s"; t0=$SECONDS
  if "step_$s" > "$WORK/logs/$s.log" 2>&1; then say "OK    $s ($((SECONDS - t0))s)"
  else say "FAIL  $s ($((SECONDS - t0))s) -> logs/$s.log"; say "STOPPED"; exit 1; fi
done
say "ALL_DONE $*"
