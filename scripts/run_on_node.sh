#!/usr/bin/env bash
# 在 OOD Code Server 会话的终端里直接按顺序跑各阶段（该终端在 Singularity 容器里，没有 sbatch）。
# 需要的会话资源：check/stage1/stage2 约 16 GB 内存；stage3/stage4 需要 1 张 GPU。
#
#   nohup bash scripts/run_on_node.sh check stage1 stage2 stage3 stage4 collect > ~/b2l_logs/run.log 2>&1 &
#   nohup bash scripts/run_on_node.sh check smoke stage4_sweep select collect > ~/b2l_logs/run.log 2>&1 &   # 学习率搜索
#
# 可用步骤：check tests smoke stage1 stage2 stage3 stage4 stage4_sweep select stage5
#           cache_vlm cache_llm captions_trial captions stage6 stage6_report stage7 eval_setup stage8 annotation_page caption_gallery publish_pages collect
# 阶段⑧（评分模型需要 GPU）：nohup bash scripts/run_on_node.sh eval_setup tests smoke stage8 collect > ~/b2l_logs/run.log 2>&1 &
# 阶段⑦（需要 GPU，几分钟）：nohup bash scripts/run_on_node.sh tests smoke stage7 collect > ~/b2l_logs/run.log 2>&1 &
# 阶段⑥（需要 GPU）：nohup bash scripts/run_on_node.sh check tests smoke cache_vlm captions_trial > ~/b2l_logs/run.log 2>&1 &
#                   nohup bash scripts/run_on_node.sh captions cache_llm stage6 collect > ~/b2l_logs/run.log 2>&1 &
# 阶段⑤只需要 CPU：nohup bash scripts/run_on_node.sh smoke stage5 collect > ~/b2l_logs/run.log 2>&1 &
#   cat /scratch/$USER/b2l/logs/node/STATUS        # 查看进度
#
# 每一步的完整输出在 $B2L_ROOT/logs/node/<step>.log；任何一步失败就停止。
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
source configs/env.sh
b2l_activate

LOGDIR="$B2L_ROOT/logs/node"
mkdir -p "$LOGDIR"
STATUS="$LOGDIR/STATUS"
: > "$STATUS"
say() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

run_step() {
  local name="$1"; shift
  say "START $name"
  local t0=$SECONDS
  if "$@" > "$LOGDIR/$name.log" 2>&1; then
    say "OK    $name ($((SECONDS - t0))s)"
  else
    say "FAIL  $name ($((SECONDS - t0))s) -> $LOGDIR/$name.log"
    tail -n 30 "$LOGDIR/$name.log"
    say "STOPPED"
    exit 1
  fi
}

step_check() {
  free -g | head -2
  nproc
  nvidia-smi || echo "(no GPU in this session)"
  python scripts/setup/check_env.py
}

step_collect() {
  # 把小文件复制进仓库目录（之后 git add / commit / push）；*.npz 和 checkpoint 留在 $B2L_ROOT
  local src="$B2L_ROOT/results/stage4/$B2L_SUBJECT" dst="results/stage4/$B2L_SUBJECT"
  mkdir -p "$dst"
  for d in "$src"/*/; do
    [ -f "$d/summary.json" ] || continue
    mkdir -p "$dst/$(basename "$d")"
    for f in summary.json metrics.csv config.yaml steps.csv val_ranks.csv train.log; do
      [ -f "$d/$f" ] && cp "$d/$f" "$dst/$(basename "$d")/"
    done
  done
  for f in "$src"/selected_*.json "$src"/sweep_*.md; do
    [ -f "$f" ] && cp "$f" "$dst/"
  done
  # 阶段⑤：除 *.npz 外全部复制（都是小文件）
  if [ -d "$B2L_ROOT/results/stage5" ]; then
    ( cd "$B2L_ROOT/results" && find stage5 -type f ! -name '*.npz' ! -name '*.npy' ) | while read -r f; do
      mkdir -p "results/$(dirname "$f")"
      cp "$B2L_ROOT/results/$f" "results/$f"
    done
  fi
  # 阶段⑥：除 checkpoint / *.npz 外全部复制（都是小文件）
  if [ -d "$B2L_ROOT/results/stage6" ]; then
    ( cd "$B2L_ROOT/results" && find stage6 -type f ! -name '*.npz' ! -name '*.npy' ! -name '*.pt' ) | while read -r f; do
      mkdir -p "results/$(dirname "$f")"
      cp "$B2L_ROOT/results/$f" "results/$f"
    done
  fi
  # 阶段⑦：除 *.npz 外全部复制
  if [ -d "$B2L_ROOT/results/stage7" ]; then
    ( cd "$B2L_ROOT/results" && find stage7 -type f ! -name '*.npz' ! -name '*.npy' ) | while read -r f; do
      mkdir -p "results/$(dirname "$f")"
      cp "$B2L_ROOT/results/$f" "results/$f"
    done
  fi
  # 阶段⑧：全部复制（都是小文件）
  if [ -d "$B2L_ROOT/results/stage8" ]; then
    ( cd "$B2L_ROOT/results" && find stage8 -type f ! -name '*.npz' ! -name '*.npy' ) | while read -r f; do
      mkdir -p "results/$(dirname "$f")"
      cp "$B2L_ROOT/results/$f" "results/$f"
    done
  fi
  # 诊断与对齐实验：除向量和 checkpoint 外全部复制
  for sub in diag align t2t; do
    if [ -d "$B2L_ROOT/results/$sub" ]; then
      ( cd "$B2L_ROOT/results" && find $sub -type f ! -name '*.npz' ! -name '*.npy' ! -name '*.pt' ! -name '*.pth' ) | while read -r f; do
        mkdir -p "results/$(dirname "$f")"
        cp "$B2L_ROOT/results/$f" "results/$f"
      done
    fi
  done
  # 参考描述（每张图一句，约 2 MB）：metadata/captions/
  if ls "$B2L_ROOT"/data/captions/*_train.csv > /dev/null 2>&1; then
    mkdir -p metadata/captions
    cp "$B2L_ROOT"/data/captions/*_train.csv "$B2L_ROOT"/data/captions/*_test.csv "$B2L_ROOT"/data/captions/*_meta.json metadata/captions/ 2>/dev/null || true
  fi
  find results metadata -type f | sort | tail -n 60
  du -sh results metadata
}

step_sweep() {
  # 学习率搜索：每条路线、每个学习率各训练一次（同 seed、同日程、同早停规则），之后用 select 挑选
  local grid="${B2L_LR_GRID:-1.0e-4 2.0e-4 5.0e-4 1.0e-3}" route lr
  for route in contrastive mse; do
    for lr in $grid; do
      echo "===== $route lr=$lr ====="
      python scripts/stage4_train_align.py --config "configs/stage4_${route}.yaml" \
        --set "train.lr=$lr" "experiment.name=${route}_seed2023_lr${lr}" || return 1
    done
  done
}

# 换一组 Adapter：B2L_S6_CONFIG 指定阶段⑥的配置，B2L_TAG 指定阶段⑦⑧用哪个 tag，例如
#   B2L_S6_CONFIG=configs/stage6_adapter_imgpre.yaml B2L_TAG=v2_imgpre_qwen25_7b bash scripts/run_on_node.sh stage6 stage7 stage8 collect
S6_CONFIG="${B2L_S6_CONFIG:-configs/stage6_adapter.yaml}"
# 换一套参考描述：B2L_CAP_CONFIG 指定阶段③描述的配置，B2L_CAP_NAME 指定对照页用哪一套（页面文件名带这个后缀），例如
#   B2L_CAP_CONFIG=configs/stage3_captions_simple.yaml B2L_CAP_NAME=qwen25vl7b_simple bash scripts/run_on_node.sh captions collect caption_gallery
CAP_CONFIG="${B2L_CAP_CONFIG:-configs/stage3_captions.yaml}"
GALLERY_ARG=""
[ -n "${B2L_CAP_NAME:-}" ] && GALLERY_ARG="--captions-name $B2L_CAP_NAME --compare-name qwen25vl7b"
TAG_ARG=""
[ -n "${B2L_TAG:-}" ] && TAG_ARG="--tag $B2L_TAG"

step_s4_variants() {
  # 阶段④同一个配置的几种设置，各用一个运行名。B2L_S4_VARIANTS 里每一项是 “运行名|设置1,设置2”，例如
  #   B2L_S4_CONFIG=configs/stage4_dual.yaml B2L_S4_VARIANTS="dual_w5|loss.map.weight=5 dual_w1|loss.map.weight=1" \
  #     bash scripts/run_on_node.sh stage4_variants
  local v name sets
  for v in ${B2L_S4_VARIANTS:?set B2L_S4_VARIANTS}; do
    name="${v%%|*}"; sets="${v#*|}"; sets="${sets//,/ }"
    echo "===== $name: $sets ====="
    python scripts/stage4_train_align.py --config "${B2L_S4_CONFIG:?set B2L_S4_CONFIG}" --set "experiment.name=$name" $sets || return 1
  done
}

step_s6_variants() {
  # 同一个阶段⑥配置的几种设置，各用一个 tag。B2L_S6_VARIANTS 里每一项是 “tag|设置1,设置2”，例如
  #   B2L_S6_CONFIG=configs/stage6_image_simple.yaml \
  #   B2L_S6_VARIANTS="v3s_img_k1|adapter.n_soft_tokens=1 v3s_img_k4|adapter.n_soft_tokens=4" bash scripts/run_on_node.sh stage6_variants
  local v tag sets
  for v in ${B2L_S6_VARIANTS:?set B2L_S6_VARIANTS}; do
    tag="${v%%|*}"; sets="${v#*|}"; sets="${sets//,/ }"
    echo "===== $tag: $sets ====="
    python scripts/stage6_train_adapter.py --config "$S6_CONFIG" --set "adapter.tag=$tag" $sets || return 1
  done
}

# Thought2Text 原方法复现参数（默认跑 author 协议下的 Qwen2.5-7B；可指定多模型与 clean 协议）：
#   T2T_PROTOCOL=author|clean
#   T2T_S1_CONFIG=configs/t2t/stage1_${T2T_PROTOCOL}.yaml
#   T2T_LLM_CONFIGS="configs/t2t/qwen25_7b_author.yaml configs/t2t/mistral_7b_v03_author.yaml configs/t2t/llama3_8b_author.yaml"
#   T2T_SUBJECTS="1,2,3,4,5,6"
#   T2T_ALL_VARIANTS="ALL,NO_STAGE2,ONLY_EEG,ONLY_OBJ,OBJ+RAND_EMB"
#   T2T_SUB_VARIANTS="ALL,NO_STAGE2"
#   T2T_JUDGE=phi4|gpt4o|both|none
#   T2T_RESUME=1   会话可能被随时取消时使用：重跑同一条命令会跳过已完成且配置一致的单元
#                  （阶段一、每个「被试 × 模式」的阶段二/三训练、每个推理变体、每个评测范围），
#                  未完成的推理变体从已保存的行继续。不设置时行为与原来完全相同。
T2T_PROTOCOL="${T2T_PROTOCOL:-author}"
T2T_S1_CONFIG="${T2T_S1_CONFIG:-configs/t2t/stage1_${T2T_PROTOCOL}.yaml}"
T2T_LLM_CONFIGS="${T2T_LLM_CONFIGS:-configs/t2t/qwen25_7b_${T2T_PROTOCOL}.yaml}"
T2T_SUBJECTS="${T2T_SUBJECTS:-1,2,3,4,5,6}"
T2T_ALL_VARIANTS="${T2T_ALL_VARIANTS:-ALL,NO_STAGE2,ONLY_EEG,ONLY_OBJ,OBJ+RAND_EMB}"
T2T_SUB_VARIANTS="${T2T_SUB_VARIANTS:-ALL,NO_STAGE2}"
T2T_JUDGE="${T2T_JUDGE:-phi4}"

step_t2t_all_train() {
  local cfg
  for cfg in $T2T_LLM_CONFIGS; do
    echo "===== T2T all train: $cfg ====="
    python scripts/t2t_stage23.py --config "$cfg" --subjects 0 --modes all,no_stage2 \
      ${T2T_S1_CKPT:+--stage1-ckpt "$T2T_S1_CKPT"} ${T2T_SET:+--set $T2T_SET} ${T2T_RESUME:+--resume} || return 1
  done
}

step_t2t_all_infer() {
  local cfg
  for cfg in $T2T_LLM_CONFIGS; do
    echo "===== T2T all infer: $cfg ($T2T_ALL_VARIANTS) ====="
    python scripts/t2t_infer.py --config "$cfg" --subjects 0 --variants "$T2T_ALL_VARIANTS" \
      ${T2T_S1_CKPT:+--stage1-ckpt "$T2T_S1_CKPT"} ${T2T_SET:+--set $T2T_SET} ${T2T_RESUME:+--resume} || return 1
  done
}

step_t2t_subject_train() {
  local cfg
  for cfg in $T2T_LLM_CONFIGS; do
    echo "===== T2T subject-wise train: $cfg (subjects=$T2T_SUBJECTS) ====="
    python scripts/t2t_stage23.py --config "$cfg" --subjects "$T2T_SUBJECTS" --modes all,no_stage2 \
      ${T2T_S1_CKPT:+--stage1-ckpt "$T2T_S1_CKPT"} ${T2T_SET:+--set $T2T_SET} ${T2T_RESUME:+--resume} || return 1
  done
}

step_t2t_subject_infer() {
  local cfg
  for cfg in $T2T_LLM_CONFIGS; do
    echo "===== T2T subject-wise infer: $cfg (subjects=$T2T_SUBJECTS, variants=$T2T_SUB_VARIANTS) ====="
    python scripts/t2t_infer.py --config "$cfg" --subjects "$T2T_SUBJECTS" --variants "$T2T_SUB_VARIANTS" \
      ${T2T_S1_CKPT:+--stage1-ckpt "$T2T_S1_CKPT"} ${T2T_SET:+--set $T2T_SET} ${T2T_RESUME:+--resume} || return 1
  done
}

step_t2t_eval() {
  local cfg
  for cfg in $T2T_LLM_CONFIGS; do
    echo "===== T2T eval: $cfg (judge=$T2T_JUDGE) ====="
    python scripts/t2t_eval.py --eval-config configs/t2t/eval.yaml --llm-config "$cfg" \
      --subjects "0,$T2T_SUBJECTS" --variants "$T2T_ALL_VARIANTS" --judge "$T2T_JUDGE" \
      ${T2T_SET:+--set $T2T_SET} ${T2T_RESUME:+--resume} || return 1
  done
}

[ $# -gt 0 ] || set -- check stage1 stage2 stage3 stage4 collect
for s in "$@"; do
  case "$s" in
    check)   run_step check step_check ;;
    stage1)  run_step stage1 python scripts/stage1_build_manifest.py --config configs/data.yaml ;;
    stage2)  run_step stage2 python scripts/stage2_prepare_eeg.py --config configs/stage2_prepare.yaml ;;
    stage3)  run_step stage3 python scripts/stage3_extract_clip.py --config configs/stage3_clip.yaml ;;
    stage4)  run_step stage4_contrastive python scripts/stage4_train_align.py --config configs/stage4_contrastive.yaml
             run_step stage4_mse python scripts/stage4_train_align.py --config configs/stage4_mse.yaml ;;
    stage4_sweep) run_step stage4_sweep step_sweep ;;
    select)  run_step select python scripts/stage4_select.py ;;
    stage5)  run_step stage5 python scripts/stage5_eval_retrieval.py --config configs/stage5_eval.yaml ;;
    smoke)   run_step smoke python scripts/smoke_test.py ;;
    tests)   run_step tests python -m pytest -q ;;
    cache_vlm) run_step cache_vlm bash scripts/setup/05_cache_llm.sh vlm ;;
    cache_llm) run_step cache_llm bash scripts/setup/05_cache_llm.sh llm ;;
    captions_trial) run_step captions_trial python scripts/stage3_make_captions.py --config "$CAP_CONFIG" --limit ${B2L_CAP_LIMIT:-12} --also ${B2L_CAP_ALSO:-} ;;
    captions) run_step captions python scripts/stage3_make_captions.py --config "$CAP_CONFIG" ;;
    captions_fresh) run_step captions python scripts/stage3_make_captions.py --config "$CAP_CONFIG" --fresh ;;   # 改了提示词之后整套重写
    stage6)  run_step stage6 python scripts/stage6_train_adapter.py --config "$S6_CONFIG" ${B2L_S6_SET:+--set $B2L_S6_SET} ;;
    stage4_variants) run_step stage4_variants step_s4_variants ;;
    stage6_variants) run_step stage6_variants step_s6_variants ;;
    diag_interface) run_step diag_interface python scripts/diag_eeg_to_image_adapter.py --adapter-tag "${B2L_ADAPTER_TAG:?set B2L_ADAPTER_TAG}" ${B2L_DIAG_ARGS:-} ;;   # 不训练：现有 EEG 向量喂给图片 Adapter
    stage6_report) run_step stage6_report python scripts/stage6_report.py --config "$S6_CONFIG" ;;
    stage7)  run_step stage7 python scripts/stage7_generate.py --config configs/stage7_generate.yaml $TAG_ARG ;;
    annotation_page) run_step annotation_page python scripts/probe_make_annotation_page.py ;;
    caption_gallery) run_step caption_gallery python scripts/make_caption_gallery.py $GALLERY_ARG ;;
    publish_pages)   # 把带图片的页面复制进仓库的 annotation/（仓库必须是私有的）
      run_step publish_pages bash -c 'mkdir -p annotation && cp "$B2L_ROOT"/annotation/*.html annotation/ && ls -la annotation/' ;;
    eval_setup) run_step eval_setup bash scripts/setup/06_eval_packages.sh ;;
    stage8)  run_step stage8 python scripts/stage8_evaluate.py --config configs/stage8_eval.yaml $TAG_ARG ;;
    stage7_report) run_step stage7_report python scripts/stage7_rewrite_comparison.py $TAG_ARG ;;   # 只重写说明文字，不重新生成（需要 B2L_TAG）
    stage8_report) run_step stage8_report python scripts/stage8_evaluate.py $TAG_ARG --parts report ;;  # 只重写报告，不重新打分
    stage8_metrics) run_step stage8_metrics python scripts/stage8_evaluate.py --config configs/stage8_eval.yaml $TAG_ARG --parts metrics report ;;
    t2t_setup) run_step t2t_setup bash scripts/setup/07_download_thought2text.sh all ;;
    t2t_audit) run_step t2t_audit python scripts/t2t_audit_data.py --config configs/t2t/base.yaml ;;
    t2t_smoke) run_step t2t_smoke python scripts/t2t_smoke_test.py ;;
    t2t_stage1) run_step t2t_stage1 python scripts/t2t_stage1.py --config "$T2T_S1_CONFIG" ${T2T_SET:+--set $T2T_SET} ${T2T_RESUME:+--resume} ;;
    t2t_all_train) run_step t2t_all_train step_t2t_all_train ;;
    t2t_all_infer) run_step t2t_all_infer step_t2t_all_infer ;;
    t2t_subject_train) run_step t2t_subject_train step_t2t_subject_train ;;
    t2t_subject_infer) run_step t2t_subject_infer step_t2t_subject_infer ;;
    t2t_eval) run_step t2t_eval step_t2t_eval ;;
    t2t_eval_author_zip) run_step t2t_eval_author_zip python scripts/t2t_eval.py --eval-config configs/t2t/eval.yaml --author-zip "${T2T_AUTHOR_ZIP:?set T2T_AUTHOR_ZIP}" --judge "$T2T_JUDGE" ;;
    t2t_full)
      run_step t2t_audit python scripts/t2t_audit_data.py --config configs/t2t/base.yaml
      run_step t2t_stage1 python scripts/t2t_stage1.py --config "$T2T_S1_CONFIG" ${T2T_SET:+--set $T2T_SET} ${T2T_RESUME:+--resume}
      run_step t2t_all_train step_t2t_all_train
      run_step t2t_all_infer step_t2t_all_infer
      run_step t2t_subject_train step_t2t_subject_train
      run_step t2t_subject_infer step_t2t_subject_infer
      run_step t2t_eval step_t2t_eval
      run_step collect step_collect ;;
    collect) run_step collect step_collect ;;
    *) say "unknown step: $s"; exit 2 ;;
  esac
done
say "ALL_DONE"
