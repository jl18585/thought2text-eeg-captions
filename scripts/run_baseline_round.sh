#!/usr/bin/env bash
# 协议 b2t_v2 的基线验收轮：A → B → C，每一部分训练、生成、统一评测、collect，然后把小结果文件提交并推送。
# 在 GPU 会话（OOD Code Server 终端）里运行，前提是已经跑过：
#   B2L_B2T_TARGETS=final bash scripts/run_on_node.sh b2t_check b2t_align b2t_vectors b2t_gpu_smoke collect
#
#   nohup bash scripts/run_baseline_round.sh > ~/b2l_logs/baseline_round.log 2>&1 &
#   tail -n 5 ~/b2l_logs/baseline_round.log ; cat /scratch/$USER/b2l/logs/node/STATUS
#
#   A = k1 标签辅助主基线及论文消融：img_final_label → all_final（ALL / ONLY_OBJ / ONLY_EEG / OBJ+RAND_EMB 等同一次生成）、all_final_nostage2
#   B = k1 独立无标签工程对照：      img_final → eeg_final、eeg_final_nostage2
#   C = k16 工程扩展：                 上面六个实验，16 个软提示
# 改进 A、B 和稳定性复核不在这一轮里。
#
# 变量：B2L_BASELINE_PARTS（默认 "A B C"）；B2L_BASELINE_PUSH=0 不提交、不推送；
#       B2L_BASELINE_DECODE_CHECK=1 先在冒烟的 Adapter 上做解码对照（float32 与 bfloat16，各约 2 分钟，只用验证集）。
# 可以重复运行：已完成的训练会被保留，已生成的测试描述不会重新生成。运行期间不要在这个目录里 git pull。
set -uo pipefail
cd "$(dirname "$0")/.."
LABEL="img_final_label all_final all_final_nostage2"
PLAIN="img_final eeg_final eeg_final_nostage2"
say() { echo "$(date '+%F %T') [baseline] $*"; }

push_results() {
  [ "${B2L_BASELINE_PUSH:-1}" = "1" ] || return 0
  git add results/b2t results/stage4 2>/dev/null
  if git diff --cached --quiet; then say "nothing new to commit after $1"; return 0; fi
  git commit -q -m "Results: protocol b2t_v2, $1 (sub-01, exploratory test split)" \
    -m "Small result files copied by scripts/run_on_node.sh collect; checkpoints and vector caches stay on the server." \
    -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01RjZQB5iF41xChvF7maDWhH" || { say "commit failed after $1"; return 0; }
  git push origin HEAD 2>&1 | tail -n 2 || say "push failed after $1 (results are committed locally)"
  say "pushed $(git log --oneline -1 | cut -c1-60)"
}

part() {  # name, group, experiments
  say "START part $1 (group $2): $3"
  B2L_B2T_GROUP="$2" B2L_B2T_EXPS="$3" bash scripts/run_on_node.sh b2t_caption b2t_eval collect || { say "FAILED part $1"; exit 1; }
  say "OK part $1"
  push_results "part $1"
}

if [ "${B2L_BASELINE_DECODE_CHECK:-0}" = "1" ]; then
  say "START decode check (validation rows, smoke adapter)"
  ( source configs/env.sh && b2l_activate
    for d in float32 bfloat16; do
      python scripts/b2t.py decode-check --group k1 --config configs/b2t/all_final.yaml --n 16 \
        --set b2t.tag=b2t_gpusmoke_k1 "b2t.llm.dtype=$d" > "$HOME/b2l_logs/decode_check_$d.log" 2>&1 || echo "decode check ($d) failed"
    done )
  bash scripts/run_on_node.sh collect > /dev/null 2>&1
  push_results "real-model smoke and decode check"
  say "OK decode check"
fi

for p in ${B2L_BASELINE_PARTS:-A B C}; do
  case "$p" in
    A) part A k1 "$LABEL" ;;
    B) part B k1 "$PLAIN" ;;
    C) part C k16 "$LABEL $PLAIN" ;;
    *) say "unknown part: $p"; exit 2 ;;
  esac
done
say "ALL_DONE"
