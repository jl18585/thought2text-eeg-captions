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
  # 诊断、对齐与 NVOL-Flow 验证实验：除大向量和 checkpoint 外全部复制（单样本 trace_sample.npz 例外）
  for sub in diag align exp_nvol b2t; do
    if [ -d "$B2L_ROOT/results/$sub" ]; then
      ( cd "$B2L_ROOT/results" && find $sub -type f \( ! -name '*.npz' -o -name 'trace_sample.npz' \) ! -name '*.npy' ! -name '*.pt' ) | while read -r f; do
        mkdir -p "results/$(dirname "$f")"
        cp "$B2L_ROOT/results/$f" "results/$f"
      done
    fi
  done
  # Stage 1 audit JSON（含 63 电极名 ch_names 与 times，用于报告和 Notebook）
  if [ -f "$B2L_ROOT/data/processed/$B2L_SUBJECT/stage1_audit.json" ]; then
    mkdir -p "metadata/$B2L_SUBJECT"
    cp "$B2L_ROOT/data/processed/$B2L_SUBJECT/stage1_audit.json" "metadata/$B2L_SUBJECT/stage1_audit.json"
  fi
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

# ---------------------------------------------------------------------------------------------------------
# 协议 b2t_v2（protocol/b2t_protocol_v2.yaml）。每一步都可以单独重跑：已完成的运行会被保留，不会重训。
#   CPU：  bash scripts/run_on_node.sh b2t_check b2t_smoke
#   GPU：  nohup bash scripts/run_on_node.sh b2t_check b2t_align b2t_vectors b2t_gpu_smoke collect > ~/b2l_logs/run.log 2>&1 &
#          B2L_B2T_GROUP=k1 B2L_B2T_EXPS="img_final_label all_final all_final_nostage2" \
#            nohup bash scripts/run_on_node.sh b2t_caption b2t_eval collect > ~/b2l_logs/run.log 2>&1 &
# 变量：B2L_B2T_GROUP（k1 = 论文方法对照；k16 = 工程扩展）、B2L_B2T_TARGETS（对齐目标，默认 "final l10 l14"）、
#       B2L_B2T_EXPS（configs/b2t/ 下的实验名，按依赖顺序写）、B2L_B2T_PARTS（train generate refnll 的子集）、
#       B2L_B2T_EVAL_PARTS（retrieval metrics clip judge report 的子集）、B2L_B2T_SET（附加的 key=value 覆盖项）。
step_b2t_align() {
  # 与 main 阶段④相同的配方和学习率网格；每个目标一个 tag，训练完用验证集 Top-5 为每条路线挑一次
  local grid="${B2L_LR_GRID:-1.0e-4 2.0e-4 5.0e-4 1.0e-3}" t route lr extra routes name
  for t in ${B2L_B2T_TARGETS:-final l10 l14}; do
    case "$t" in
      final) extra=""; routes="contrastive mse" ;;
      l10|l14) extra="features.name=clip_vitl14_$t features.dim=1024 model.proj_dim=1024"; routes="contrastive" ;;
      *) echo "unknown alignment target: $t"; return 2 ;;
    esac
    for route in $routes; do
      for lr in $grid; do
        name="${route}_${t}_lr${lr}"
        if [ -f "$B2L_ROOT/results/stage4/$B2L_SUBJECT/$name/summary.json" ]; then echo "===== $name: finished run kept ====="; continue; fi
        echo "===== $name ====="
        python scripts/stage4_train_align.py --config configs/b2t/align.yaml --set "experiment.tag=b2t_v2_$t" \
          "experiment.name=$name" "loss.route=$route" "train.lr=$lr" $extra || return 1
      done
    done
    python scripts/stage4_select.py --config configs/b2t/align.yaml --tag "b2t_v2_$t" || return 1
  done
}

step_b2t_vectors() {
  python scripts/b2t.py vectors --name nice_final --selected b2t_v2_final --route contrastive || return 1
  python scripts/b2t.py vectors --name nice_final_mse --selected b2t_v2_final --route mse || return 1
  if [ -f "$B2L_ROOT/results/stage4/$B2L_SUBJECT/selected_b2t_v2_l10.json" ] && [ -f "$B2L_ROOT/results/stage4/$B2L_SUBJECT/selected_b2t_v2_l14.json" ]; then
    python scripts/b2t.py select-layer || return 1          # 只看验证集；写 layer_selection.json 并导出 nice_mid
  else
    echo "(intermediate-layer runs not found: nice_mid not exported; run b2t_align with B2L_B2T_TARGETS=\"l10 l14\" first)"
  fi
}

B2T_GROUP="${B2L_B2T_GROUP:-}"      # k1 = 论文方法对照（1 个软提示）；k16 = 工程扩展（16 个软提示）

step_b2t_caption_one() {
  python scripts/b2t.py caption --group "${B2T_GROUP:?set B2L_B2T_GROUP=k1 or k16}" --config "configs/b2t/$1.yaml" \
    ${B2L_B2T_PARTS:+--parts $B2L_B2T_PARTS} ${B2L_B2T_SET:+--set $B2L_B2T_SET}
  local rc=$?
  if [ $rc -eq 3 ]; then echo "($1: test captions already generated for this tag; kept)"; return 0; fi
  return $rc
}

step_b2t_gpu_smoke() {
  # 真实模型（Qwen2.5-7B）的最小冒烟，只用训练 / 验证数据，不读测试集，不写入正式 tag。
  #   k1：图片预训练（带标签）→ EEG 适配（带标签，标签来自 EEG 检索，提示词长度各不相同）→ 无标签图片预训练
  #   k16：图片预训练（带标签 / 无标签）
  # 每个只训练 60 步、评估 2 次、为 100 张验证图生成描述；记录每步耗时、显存峰值、KV-cache 解码吞吐、
  # 提前结束（end token）的比例、有无缓存两种解码逐句是否一致。然后外推预算。
  local g e set
  nvidia-smi --query-gpu=name,memory.total --format=csv || true
  for g in k1 k16; do
    set="b2t.tag=b2t_gpusmoke_$g b2t.train.max_steps=60 b2t.train.eval_every_steps=30 b2t.generate.val_limit=100"
    for e in img_final_label $([ "$g" = k1 ] && echo all_final) img_final; do
      python scripts/b2t.py caption --group "$g" --any-tag --config "configs/b2t/$e.yaml" --parts train --set $set || return 1
    done
  done
  python scripts/b2t.py budget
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
    clip_layers) run_step clip_layers python scripts/stage3_extract_clip_layers.py --config configs/stage3_clip_layers.yaml ${B2L_CLIP_LAYERS_SET:+--set $B2L_CLIP_LAYERS_SET} ;;
    gate1_nvol) run_step gate1_nvol python scripts/exp_gate1_nvol_matrix.py --config "${B2L_G1_CONFIG:-configs/exp_gate1_nvol.yaml}" ${B2L_G1_SET:+--set $B2L_G1_SET} ;;
    gate2_flow) run_step gate2_flow python scripts/exp_gate2_flow_bridge.py --config "${B2L_G2_CONFIG:-configs/exp_gate2_flow.yaml}" ${B2L_G2_SET:+--set $B2L_G2_SET} ;;
    gate3_dual) run_step gate3_dual python scripts/exp_gate3_dual_llm.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm.yaml}" ${B2L_G3_SET:+--set $B2L_G3_SET} ;;
    gate4_probe) run_step gate4_probe python scripts/exp_gate4_causal_probe.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm.yaml}" ${B2L_PROBE_JSON:+--probe-json "$B2L_PROBE_JSON"} ${B2L_G4_SET:+--set $B2L_G4_SET} ;;
    nvol_test_eval) run_step nvol_test_eval python scripts/exp_eval_test_nvol.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" ${B2L_TEST_ARGS:-} ;;
    nvol_gate4_stats) run_step nvol_gate4_stats python scripts/exp_gate4_stats.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" --split both ${B2L_PROBE_JSON:+--probe-json "$B2L_PROBE_JSON"} ${B2L_G4_STATS_ARGS:-} ;;
    nvol_export_assets) run_step nvol_export_assets python scripts/exp_export_report_assets.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" ${B2L_TRACE_ARGS:-} ;;
    nvol_report_bundle)
      run_step nvol_test_eval python scripts/exp_eval_test_nvol.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" ${B2L_TEST_ARGS:-}
      run_step nvol_gate4_stats python scripts/exp_gate4_stats.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" --split both ${B2L_PROBE_JSON:+--probe-json "$B2L_PROBE_JSON"} ${B2L_G4_STATS_ARGS:-}
      run_step nvol_export_assets python scripts/exp_export_report_assets.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" ${B2L_TRACE_ARGS:-}
      run_step collect step_collect ;;
    nvol_report_resume)
      run_step nvol_test_report python scripts/exp_eval_test_nvol.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" --parts report
      run_step nvol_gate4_stats python scripts/exp_gate4_stats.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" --split both ${B2L_PROBE_JSON:+--probe-json "$B2L_PROBE_JSON"} ${B2L_G4_STATS_ARGS:-}
      run_step nvol_export_assets python scripts/exp_export_report_assets.py --config "${B2L_G3_CONFIG:-configs/exp_gate3_dual_llm_v3.yaml}" ${B2L_TRACE_ARGS:-}
      run_step collect step_collect ;;
    b2t_check) run_step b2t_check python scripts/b2t.py check ;;
    b2t_smoke) run_step b2t_smoke python scripts/b2t.py smoke ;;
    b2t_align) run_step b2t_align step_b2t_align ;;
    b2t_vectors) run_step b2t_vectors step_b2t_vectors ;;
    b2t_stage5) run_step b2t_stage5 python scripts/stage5_eval_retrieval.py --config configs/stage5_eval.yaml --tag b2t_v2_final --set split.mode=concept ;;
    b2t_gpu_smoke) run_step b2t_gpu_smoke step_b2t_gpu_smoke ;;
    b2t_caption)
      for e in ${B2L_B2T_EXPS:?set B2L_B2T_EXPS, e.g. "img_final_label all_final all_final_nostage2"}; do
        [ -f "configs/b2t/$e.yaml" ] || { say "unknown experiment: $e"; exit 2; }
        run_step "b2t_caption_${B2T_GROUP:?set B2L_B2T_GROUP=k1 or k16}_$e" step_b2t_caption_one "$e"
      done ;;
    b2t_eval) run_step "b2t_eval_${B2T_GROUP:?set B2L_B2T_GROUP=k1 or k16}" python scripts/b2t.py eval --group "$B2T_GROUP" ${B2L_B2T_EVAL_PARTS:+--parts $B2L_B2T_EVAL_PARTS} ${B2L_B2T_SET:+--set $B2L_B2T_SET} ;;
    b2t_manifest) run_step b2t_manifest python scripts/b2t.py manifest --results-root "$B2L_ROOT/results" ;;
    collect) run_step collect step_collect ;;
    *) say "unknown step: $s"; exit 2 ;;
  esac
done
say "ALL_DONE"
