#!/usr/bin/env bash
# Formal token-KD runs on feat/t2t-stage2-token-kd, full Stage-1 budget (configs/t2t/stage1_clean.yaml).
# Lives outside the repo. Safe to re-run after a cancelled session: finished units are skipped, training resumes by epoch.
#   (nohup bash ~/b2l_logs/kd_formal.sh train "A D E B C" 42 > /dev/null 2>&1 &)
#   (nohup bash ~/b2l_logs/kd_formal.sh test "A D E B C" 42 > /dev/null 2>&1 &)
set -uo pipefail
PHASE="${1:-train}"; ARMS="${2:-A D E B C}"; SEED="${3:-42}"; MB=16
REPO=/scratch/GITHUB_USER/thought2text-eeg-captions
LOG="$HOME/b2l_logs/kd/formal_s$SEED"; mkdir -p "$LOG"; ST="$LOG/STATUS.log"
say() { echo "$(date '+%F %T') $*" >> "$ST"; }
exec 9> "$LOG/.lock"; flock -n 9 || { say "SKIP another driver holds the lock"; exit 1; }
cd "$REPO" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = feat/t2t-stage2-token-kd ] || { say "FAIL wrong branch"; exit 1; }
source configs/env.sh; b2l_activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" TOKENIZERS_PARALLELISM=false
KD="python -m b2l.t2t.kd_experiment"
run() { local name="$1"; shift; say "START $name"; local t0=$SECONDS
if "$@" >> "$LOG/$name.log" 2>&1; then say "OK $name ($((SECONDS - t0))s)"
else say "FAIL $name ($((SECONDS - t0))s)"; tail -n 25 "$LOG/$name.log" >> "$ST"; case "$name" in prepare|train_*|infer_*) say STOPPED; exit 1 ;; esac; fi; }
say "=== $PHASE arms=$ARMS seed=$SEED head=$(git rev-parse --short HEAD) pid=$$"
case "$PHASE" in
train)
run prepare $KD prepare --seed "$SEED"
for g in $ARMS; do
run "train_$g" $KD train --group "$g" --seed "$SEED" --microbatch $MB
run "ctl2_$g" $KD controls --phase stage2 --group "$g" --seed "$SEED" --microbatch $MB --limit 40
run "adapt_$g" $KD adapt --group "$g" --seed "$SEED" --microbatch $MB
run "ctl3_$g" $KD controls --phase stage3 --group "$g" --seed "$SEED" --microbatch $MB --limit 40
done ;;
test)
for g in $ARMS; do
run "infer_$g" $KD infer --group "$g" --seed "$SEED" --microbatch $MB
run "ctltest_$g" $KD controls --group "$g" --seed "$SEED" --microbatch $MB --split test
done ;;
*) say "unknown phase"; exit 2 ;;
esac
say "=== $PHASE done"
