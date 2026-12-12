#!/usr/bin/env bash
# Token-KD experiment driver for an OOD Code Server GPU session (the container has no sbatch).
# Safe to run again after a cancelled session: finished units are skipped and training resumes by epoch.
#
#   (nohup bash scripts/t2t_kd_run.sh <phases> "<groups>" <seed> > /dev/null 2>&1 &)
#   progress: ~/b2l_logs/kd/formal_s<seed>/STATUS.log, one log per step in the same directory
#
# <phases> is a comma-separated list, run in order:
#   train    prepare (group-A classifier + shared image teacher), then per group: Stage 1, 40-trial controls on
#            the frozen Stage-2 projector, Stage-3 adaptation, 40-trial controls after adaptation
#   valfull  per group: controls for every eligible validation trial, before and after adaptation
#            (about 50 min per pass per group on an A100; two groups fit on a 40 GB card at once: start a second
#            driver with KD_LOCK=<name> so the two do not share the lock)
#   freeze   manifest, table and checkpoint hashes under results/t2t_kd/seed<seed>/ (scripts/t2t_kd_freeze.py)
#   rgb      fetch the RGB originals the paired scorer needs (authors' Google Drive folder)
#   score    RGB audit, paired forced-choice scores, vector norms and the validation report
#   scorercheck  controls for the scorer itself: reference captions (positive / negative control) and the
#            image teacher's own captions for the right picture against another picture of the class
#   test     per group: held-out inference (ALL, ONLY_EEG, ONLY_OBJ, OBJ+RAND_EMB) and full test-split controls
#   scoretest  the same scoring and report on the test-split controls
#
# The seed-42 runs of 2026-11-29/30 were started with an earlier copy of this file kept outside the repository
# (results/t2t_kd/seed42/driver/kd_formal.sh); its train phase runs the same commands as `train` here.
set -uo pipefail
PHASES="${1:?phases}"; ARMS="${2:-A B C D E}"; SEED="${3:-42}"; MB="${KD_MICROBATCH:-16}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO" || exit 1
LOG="${KD_LOG_DIR:-$HOME/b2l_logs/kd/formal_s$SEED}"; mkdir -p "$LOG"; ST="$LOG/STATUS.log"
say() { echo "$(date '+%F %T') $*" >> "$ST"; }
exec 9> "$LOG/.lock${KD_LOCK:+_$KD_LOCK}"; flock -n 9 || { say "SKIP another driver holds the lock ($PHASES)"; exit 1; }
source configs/env.sh; b2l_activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" TOKENIZERS_PARALLELISM=false
KD="python -m b2l.t2t.kd_experiment"
OUT="results/t2t_kd/seed$SEED"
T2T="$B2L_ROOT/results/t2t"

run() { # run <name> <cmd...>; training and inference failures stop the driver, diagnostics only get logged
  local name="$1"; shift; say "START $name"; local t0=$SECONDS
  if "$@" >> "$LOG/$name.log" 2>&1; then say "OK $name ($((SECONDS - t0))s)"
  else say "FAIL $name ($((SECONDS - t0))s)"; tail -n 25 "$LOG/$name.log" >> "$ST"
    case "$name" in prepare|train_*|infer_*|ctlval_*|ctltest_*|kdscore_*) say STOPPED; exit 1 ;; esac; fi; }

ctl_file() { # ctl_file <group> <split> <phase>  -> the one full control file of that group, or nothing
  ls "$T2T"/kd_"$1"_s"$SEED"_*_kd_teacher_*/*/clean/all/controls/controls_"$2"_pairs2023_full_"$3".jsonl 2> /dev/null
}

controls_full() { # controls_full <group> <split> <step prefix>: every eligible trial, before and after adaptation
  local g="$1" split="$2" step="$3"
  if [ -n "$(ctl_file "$g" "$split" stage2)" ] && [ -n "$(ctl_file "$g" "$split" stage3)" ]; then
    say "SKIP ${step}_$g (files exist)"
  elif [ -n "$(ctl_file "$g" "$split" stage2)" ]; then   # a cancelled session can leave only the first half
    run "${step}_$g" $KD controls --group "$g" --seed "$SEED" --microbatch "$MB" --split "$split" --phase stage3
  else
    run "${step}_$g" $KD controls --group "$g" --seed "$SEED" --microbatch "$MB" --split "$split"
  fi
}

score_split() { # score_split <split>
  local split="$1" dest="$T2T/kd_score_${1}_seed$SEED" rep="$OUT/${1}_scoring" phase g f s3=()
  mkdir -p "$rep"
  local s2=()
  for g in $ARMS; do
    for phase in stage2 stage3; do
      f="$(ctl_file "$g" "$split" "$phase")"
      [ "$(echo "$f" | grep -c .)" = 1 ] || { say "FAIL score: expected one $split $phase control file for $g, got: $f"; exit 1; }
      if [ "$phase" = stage2 ]; then s2+=("$f"); else s3+=("$f"); fi
    done
  done
  run "rgbaudit_$split" python scripts/t2t_kd_rgb_audit.py --split "$split" --controls "${s3[@]}" "${s2[@]}" --out "$rep/rgb_audit.json"
  run "kdscore_${split}_stage2" python -m b2l.t2t.kd_score "${s2[@]}" --out "$dest/stage2"
  run "kdscore_${split}_stage3" python -m b2l.t2t.kd_score "${s3[@]}" --out "$dest/stage3"
  run "norms_$split" python scripts/t2t_kd_norms.py --manifest "$OUT/manifest.json" --split "$split" --out "$rep/norms.json"
  run "report_$split" python scripts/t2t_kd_val_report.py --score-dir "$dest" --groups "${ARMS// /}" --out "$rep" \
    --norms "$rep/norms.json" --rgb-audit "$rep/rgb_audit.json" \
    --title "Token-KD groups, seed $SEED: $split-split paired RGB scoring"
  # per-trial scores and the blinded review sheet are small; the unblinding key stays on the cluster
  for phase in stage2 stage3; do
    mkdir -p "$rep/$phase"
    cp "$dest/$phase"/system_*.csv "$dest/$phase/summary.json" "$rep/$phase/" 2> /dev/null
  done
  cp "$dest/stage3/blind_review.csv" "$rep/blind_review_stage3.csv" 2> /dev/null
  sha256sum "$dest/stage3/blind_key.csv" > "$rep/blind_key_stage3.sha256" 2> /dev/null
}

say "=== $PHASES arms=$ARMS seed=$SEED head=$(git rev-parse --short HEAD) pid=$$"
for PHASE in ${PHASES//,/ }; do
  case "$PHASE" in
  train)
    run prepare $KD prepare --seed "$SEED"
    for g in $ARMS; do
      run "train_$g" $KD train --group "$g" --seed "$SEED" --microbatch "$MB"
      run "ctl2_$g" $KD controls --phase stage2 --group "$g" --seed "$SEED" --microbatch "$MB" --limit 40
      run "adapt_$g" $KD adapt --group "$g" --seed "$SEED" --microbatch "$MB"
      run "ctl3_$g" $KD controls --phase stage3 --group "$g" --seed "$SEED" --microbatch "$MB" --limit 40
    done ;;
  valfull)
    for g in $ARMS; do controls_full "$g" val ctlval; done ;;
  freeze)
    run freeze python scripts/t2t_kd_freeze.py --seed "$SEED" --groups "${ARMS// /}" --check --driver-logs "$LOG"
    mkdir -p "$OUT/driver"; cp "$HOME/b2l_logs/kd_formal.sh" "$OUT/driver/" 2> /dev/null ;;
  rgb)
    run fetch_rgb env T2T_FETCH_RGB=1 bash scripts/setup/07_download_thought2text.sh data ;;
  score) score_split val ;;
  scorercheck)  # is the forced choice able to see picture-specific captions, and what does the image teacher reach?
    rep="$OUT/val_scoring"; dest="$T2T/kd_score_val_seed$SEED"; mkdir -p "$rep"
    run scorercheck python scripts/t2t_kd_scorer_check.py --controls "$(ctl_file "${ARMS%% *}" val stage3)" --out "$rep/scorer_check.json"
    probe_file() { ls "$T2T"/kd_A_s"$SEED"_*_kd_teacher_*/*/clean/all/controls/probe_val_pairs2023_full_teacher.jsonl 2> /dev/null; }
    [ -n "$(probe_file)" ] || run teacher_probe $KD probe --seed "$SEED"
    run kdscore_teacher python -m b2l.t2t.kd_score "$(probe_file)" --out "$dest/teacher"
    cp "$dest/teacher/summary.json" "$rep/teacher_probe_summary.json" 2> /dev/null
    cp "$(probe_file)" "$rep/teacher_probe_val_full.jsonl" 2> /dev/null ;;
  test)
    for g in $ARMS; do
      run "infer_$g" $KD infer --group "$g" --seed "$SEED" --microbatch "$MB"
      controls_full "$g" test ctltest
    done ;;
  scoretest) score_split test ;;
  *) say "unknown phase $PHASE"; exit 2 ;;
  esac
done
say "=== $PHASES done"
