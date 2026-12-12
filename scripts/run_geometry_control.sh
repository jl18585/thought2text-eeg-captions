#!/usr/bin/env bash
# MSE 几何对照在测试集上的检索与几何（只是诊断，不训练描述系统）：把 nice_final_mse 加进 k1 组评测的 retrieval 部分，
# 然后只重写报告（不重跑文字指标、CLIP、评委）。CPU 即可，几十秒。
#   nohup bash scripts/run_geometry_control.sh > ~/b2l_logs/geometry_control.log 2>&1 &
# B2L_WAIT_FOR=<进程名片段>：先等这个进程结束（例如 run_baseline_round.sh），避免与正在跑的评测同时写文件。
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "$(date '+%F %T') [geometry] $*"; }
if [ -n "${B2L_WAIT_FOR:-}" ]; then
  say "waiting for $B2L_WAIT_FOR"
  while pgrep -f "$B2L_WAIT_FOR" > /dev/null; do sleep 60; done
fi
for g in ${B2L_GEOMETRY_GROUPS:-k1}; do
  B2L_B2T_GROUP="$g" B2L_B2T_EVAL_PARTS="retrieval report" B2L_B2T_SET="b2t.evaluation.retrieval_caches=[nice_final_mse]" \
    bash scripts/run_on_node.sh b2t_eval collect || { say "FAILED ($g)"; exit 1; }
done
if [ "${B2L_BASELINE_PUSH:-1}" = "1" ]; then
  git add results/b2t results/stage4 2>/dev/null
  if ! git diff --cached --quiet; then
    git commit -q -m "Results: protocol b2t_v2, test-split geometry of the MSE control (sub-01, exploratory test split)" \
      -m "Retrieval and geometry of the nice_final_mse vectors on the 200 test pictures; no caption system is trained on them." \
      -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01RjZQB5iF41xChvF7maDWhH"
    git push origin HEAD 2>&1 | tail -n 2 || say "push failed (results are committed locally)"
  fi
fi
say "ALL_DONE"
