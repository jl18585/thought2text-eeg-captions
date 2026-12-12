#!/usr/bin/env bash
# 统一提交入口：自动带上账号、分区、日志路径。
#   bash slurm/submit.sh gpu_check
#   bash slurm/submit.sh stage1_2                     # CPU：阶段①②
#   bash slurm/submit.sh stage3_clip                  # GPU：CLIP 特征
#   bash slurm/submit.sh stage4 contrastive           # GPU：路线 A
#   bash slurm/submit.sh stage4 mse                   # GPU：路线 B
#   bash slurm/submit.sh stage4_both                  # 两条路线各一个作业
# 额外 sbatch 参数用 SBATCH_EXTRA 传，如 SBATCH_EXTRA="--dependency=afterok:12345"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"; source configs/env.sh

if [ "$B2L_SLURM_ACCOUNT" = "CHANGE_ME" ] || [ "$B2L_GPU_PARTITION" = "CHANGE_ME" ]; then
  echo "!! 先在 configs/env.local.sh 里填 B2L_SLURM_ACCOUNT / B2L_GPU_PARTITION（见 env.local.sh.example）"
  exit 1
fi
mkdir -p "$B2L_ROOT/logs/slurm"
LOG="--output=$B2L_ROOT/logs/slurm/%x_%j.out"
GPU="--account=$B2L_SLURM_ACCOUNT --partition=$B2L_GPU_PARTITION $LOG ${SBATCH_EXTRA:-}"
CPU="--account=$B2L_SLURM_ACCOUNT --partition=$B2L_CPU_PARTITION $LOG ${SBATCH_EXTRA:-}"

case "${1:-}" in
  gpu_check)    sbatch $GPU slurm/gpu_check.sbatch ;;
  stage1_2)     sbatch $CPU slurm/stage1_2_cpu.sbatch ;;
  stage3_clip)  sbatch $GPU slurm/stage3_clip.sbatch ;;
  stage4)       sbatch $GPU --job-name="b2l_s4_${2:?route}" --export=ALL,ROUTE="$2" slurm/stage4_align.sbatch ;;
  stage4_both)  for r in contrastive mse; do
                  sbatch $GPU --job-name="b2l_s4_$r" --export=ALL,ROUTE="$r" slurm/stage4_align.sbatch
                done ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
echo "日志：$B2L_ROOT/logs/slurm/   查看队列：squeue -u \$USER"
