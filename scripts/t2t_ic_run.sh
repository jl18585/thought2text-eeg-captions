#!/usr/bin/env bash
# Instance-contrastive Stage-1 pilot driver for an OOD Code Server GPU session (the container has no sbatch).
# Safe to run again after a cancelled session: finished arms are skipped, training resumes by epoch.
#
#   (nohup bash scripts/t2t_ic_run.sh <phases> <seed> > /dev/null 2>&1 &)
#   progress: ~/b2l_logs/ic/seed<seed>/STATUS.log, one log per step in the same directory
#
# <phases> is a comma-separated list, run in order:
#   check      unit tests of the new term, of the token-KD code and of the Thought2Text pipeline
#   audit      split picture sets, feature cache, frozen checkpoints of groups A-E and the shared teacher
#   diagnose   EEG-to-picture retrieval of the selected Stage-1 checkpoints of groups A-E (validation split)
#   calibrate  weights of the two contrastive terms from gradient norms at the group-A checkpoint
#   smoke      one real-data epoch of arm R2 (separate run name; not used for any result)
#   train      arms R0, R1, R2: 10 epochs each from the group-A checkpoint
#   compare    retrieval of the epoch-10 checkpoints, paired against R0
#   collect    copy the small result files into results/t2t_instance_contrastive/seed<seed>/ and freeze the manifest
#   sensitivity  exploratory, outside the decision rule: arm R2 with IC_SCALES (default "10 100") times the
#              calibrated weight, then the same comparison with these arms added, on validation and on train
#   fitcheck   the comparison on the training split (what each encoder has fitted to its training pictures)
# Generation stage, only after the decision record names a candidate (IC_GEN_ARMS="R0 <candidate>"):
#   adapt      Stage-3 adaptation of each arm from the shared clean Stage-2 projector (5 epochs, lowest val loss)
#   gensmoke   captions for the first 8 eligible validation trials of each arm
#   controls   captions for every eligible validation trial of one arm (IC_ARM); run one driver per arm with
#              IC_LOCK=<name> to use the GPU for both at once
#   score      paired RGB forced choice (b2l.t2t.kd_score) and the generation report
set -uo pipefail
PHASES="${1:?phases}"; SEED="${2:-42}"; EPOCHS="${IC_EPOCHS:-10}"; ARMS="${IC_ARMS:-R0 R1 R2}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO" || exit 1
LOG="${IC_LOG_DIR:-$HOME/b2l_logs/ic/seed$SEED}"; mkdir -p "$LOG"; ST="$LOG/STATUS.log"
say() { echo "$(date '+%F %T') $*" >> "$ST"; }
exec 9> "$LOG/.lock${IC_LOCK:+_$IC_LOCK}"; flock -n 9 || { say "SKIP another driver holds the lock ($PHASES)"; exit 1; }
source configs/env.sh; b2l_activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" TOKENIZERS_PARALLELISM=false
IC="python -m b2l.t2t.ic_experiment"; GEN="python -m b2l.t2t.ic_generation"; GEN_ARMS="${IC_GEN_ARMS:-R0 R2}"
SCALES="${IC_SCALES:-10 100}"; EXTRA=""; for k in $SCALES; do EXTRA="$EXTRA R2x$k"; done
OUT="results/t2t_instance_contrastive/seed$SEED"
SRC="$B2L_ROOT/results/t2t/ic_seed$SEED"

run() { # run <name> <cmd...>; a failed step stops the driver
  local name="$1"; shift; say "START $name"; local t0=$SECONDS
  if "$@" >> "$LOG/$name.log" 2>&1; then say "OK $name ($((SECONDS - t0))s)"
  else say "FAIL $name ($((SECONDS - t0))s)"; tail -n 25 "$LOG/$name.log" >> "$ST"; say STOPPED; exit 1; fi; }

say "=== $PHASES seed=$SEED epochs=$EPOCHS head=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l) pid=$$"
for PHASE in ${PHASES//,/ }; do
  case "$PHASE" in
  check)     run pytest python -m pytest -q tests/test_t2t_instance_contrastive.py tests/test_t2t_kd.py tests/test_t2t.py ;;
  audit)     run audit $IC audit --seed "$SEED" ;;
  diagnose)  run diagnose $IC diagnose --seed "$SEED" ;;
  calibrate) run calibrate $IC calibrate --seed "$SEED" ;;
  smoke)     run smoke_R2 $IC train --arm R2 --seed "$SEED" --epochs 1 ;;
  train)     for a in $ARMS; do run "train_$a" $IC train --arm "$a" --seed "$SEED" --epochs "$EPOCHS"; done ;;
  compare)   run compare $IC compare --seed "$SEED" --epochs "$EPOCHS" ;;
  sensitivity)
    for k in $SCALES; do run "train_R2x$k" $IC train --arm R2 --weight-scale "$k" --seed "$SEED" --epochs "$EPOCHS"; done
    run compare_sensitivity $IC compare --seed "$SEED" --epochs "$EPOCHS" --extra-arms $EXTRA
    run compare_sensitivity_train $IC compare --seed "$SEED" --epochs "$EPOCHS" --extra-arms $EXTRA --split train --shuffles 100 ;;
  fitcheck)  run compare_train $IC compare --seed "$SEED" --epochs "$EPOCHS" --split train --shuffles 100 ;;
  collect)
    mkdir -p "$OUT"
    for d in "$SRC"/audit "$SRC"/calibration "$SRC"/diagnosis_*; do
      [ -d "$d" ] && { mkdir -p "$OUT/$(basename "$d")"; cp "$d"/* "$OUT/$(basename "$d")/"; }
    done
    s3=(); for a in $GEN_ARMS; do   # Stage-3 projectors of the arms that went on to generation, if any
      f="$(ls "$B2L_ROOT"/checkpoints/t2t/ic_"$a"_s"$SEED"_*_kd_teacher_*/*/clean/all/all/projector_best.pt 2> /dev/null | head -n 1)"
      [ -n "$f" ] && s3+=("$a/stage3/projector_best.pt=$f"); done
    extra=(); for k in $SCALES; do ls -d "$B2L_ROOT"/checkpoints/t2t/stage1/ic_R2x"$k"_s"$SEED"_* > /dev/null 2>&1 && extra+=("R2x$k"); done
    run freeze python scripts/t2t_ic_freeze.py --seed "$SEED" --epochs "$EPOCHS" --driver-logs "$LOG" --extra-arms ${extra[@]+"${extra[@]}"} \
      --extra-checkpoints ${s3[@]+"${s3[@]}"} ;;
  adapt)     for a in $GEN_ARMS; do run "adapt_$a" $GEN adapt --arm "$a" --seed "$SEED" --epochs "$EPOCHS"; done ;;
  gensmoke)  for a in $GEN_ARMS; do run "gensmoke_$a" $GEN controls --arm "$a" --seed "$SEED" --epochs "$EPOCHS" --limit 8; done ;;
  controls)  for a in ${IC_ARM:-$GEN_ARMS}; do run "controls_$a" $GEN controls --arm "$a" --seed "$SEED" --epochs "$EPOCHS"; done ;;
  score)
    files=(); for a in $GEN_ARMS; do
      f="$(ls "$B2L_ROOT"/results/t2t/ic_"$a"_s"$SEED"_*/*/clean/all/controls/ic_controls_val_pairs2023_full_stage3.jsonl 2> /dev/null)"
      [ "$(echo "$f" | grep -c .)" = 1 ] || { say "FAIL score: expected one caption file for $a, got: $f"; exit 1; }
      files+=("$f"); done
    run kdscore python -m b2l.t2t.kd_score "${files[@]}" --out "$SRC/generation/kd_score"
    mkdir -p "$OUT/generation"
    run genreport python scripts/t2t_ic_generation_report.py --names $GEN_ARMS --controls "${files[@]}" \
      --score-dir "$SRC/generation/kd_score" --out "$OUT/generation"
    i=0; for a in $GEN_ARMS; do
      cp "${files[$i]}" "$OUT/generation/captions_$a.jsonl"; cp "${files[$i]%.jsonl}.meta.json" "$OUT/generation/captions_$a.meta.json"
      cp "$SRC/generation/kd_score/system_$i.csv" "$OUT/generation/scores_$a.csv"; i=$((i + 1)); done
    cp "$SRC/generation/kd_score/summary.json" "$OUT/generation/kd_score_summary.json"
    cp "$SRC/generation"/pairing_val_seed2023.json "$OUT/generation/" ;;
  *) say "unknown phase $PHASE"; exit 2 ;;
  esac
done
say "=== $PHASES done"
