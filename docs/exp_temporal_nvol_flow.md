# 方向 1 验证实验：时间-层级解耦的 NVOL-to-MLLM 桥接（`exp_nvol`）

目的：在不触碰 200 个独立测试条件的前提下，在概念级零样本验证集（`splits/train_val_seed2023_concept.json`，74 个未见概念 = 740 张图）上按四道关卡逐一验证四个可证伪假设：

1. **Gate 1（H1：神经可见度峰值 + 时空-层级解耦）**：`3` 个神经生理时间窗（早期 `48–220 ms` `[12, 55)`、晚期 `200–560 ms` `[50, 140)`、全窗 `0–600 ms` `[0, 150)`）× `8` 个 `CLIP ViT-L/14` 视觉/文本层级目标（`L4/8/10/12/14/18`、`final_768`、`clip_text`），配合 4 试次动态子集平均、`channel_zscore`、SoftCLIP、可学习温度 $\tau$ 与 CSLS 去 hubness。
2. **Gate 2（H2：条件 Flow Matching 流形桥接）**：冻结 Gate 1 对比编码器，训练轻量 AdaLN-ResMLP **Conditional Rectified Flow**（8 步确定性 Heun ODE 积分 + 多样本不确定度），与 `Raw`、`Recentered`、`MapHead (detach=true)` 对比几何保真度与防塌缩效果。
3. **Gate 3（H3：CapDec 噪声预训双流 Adapter + 零微调 7 组受控消融）**：只在训练图片特征上施加球面 CapDec 噪声训练双流（8 Mid + 8 High = 16 tokens）与单流（16 tokens）Adapter 后**永久冻结**，零微调直插 Gate 2 输出，对比 `G3-0` 上限、`G3-1` 单层最终基线、`G3-2` 单层中层、`G3-3` 混杂双流、`G3-4` 正配解耦（Ours）、**`G3-5` 反配证伪对照（Early→High + Late→Mid）**、`G3-6` 打乱对照。
4. **Gate 4（H4：因果 Token 遮蔽与属性/关系双分离）**：对 `G3-4` 分别将 Mid 或 High 流替换为训练均值向量生成对比描述，并对接 [`docs/probe_annotation.md`](probe_annotation.md) 导出的人工短语对标注。

---

## 在 NYU HPC OOD GPU 会话中一键运行（单张 A100-40GB，全程约 1.5–2 小时）

```bash
cd /scratch/$USER/EEG_brain-to-language
git fetch origin && git checkout feat/temporal-nvol-flow && git pull
source configs/env.sh && b2l_activate

# 第 1 步：提取 CLIP ViT-L/14 多层视觉特征 + 简短描述文本特征（~3 分钟）并跑 Gate 1（~25 分钟）
nohup bash scripts/run_on_node.sh tests clip_layers gate1_nvol collect > ~/b2l_logs/nvol_g1.log 2>&1 &
cat /scratch/$USER/b2l/logs/node/STATUS
```

查看 Gate 1 报告：`results/exp_nvol/sub-01/nvol_v1/gate1/gate1_report.md`（若 `H1` 通过或选定中层后，继续跑 Gate 2–4）：

```bash
# 第 2 步：跑 Gate 2（Flow Matching，~20 分钟）→ Gate 3（CapDec 双流 7 组消融，~45 分钟）→ Gate 4（因果遮蔽，~5 分钟）并汇总小文件
nohup bash scripts/run_on_node.sh gate2_flow gate3_dual gate4_probe collect > ~/b2l_logs/nvol_g234.log 2>&1 &
cat /scratch/$USER/b2l/logs/node/STATUS
```

若已有人工探查标注 JSON（如 `metadata/probes/probe_annotations_val_*.json`），运行 Gate 4 时附带环境变量即可自动输出视觉属性 vs. 语义/关系双分离统计：

```bash
B2L_PROBE_JSON=metadata/probes/probe_annotations_val_<name>.json bash scripts/run_on_node.sh gate4_probe collect
```

### 第 3 步（定稿后一次性补齐 4 项报告资产）：200 测试集 Thought2Text 全套评估 + Gate 4 统计显著性 + 定性原图 + 单样本全链路张量 trace

在 A100 GPU 会话中一键执行（全程约 10–15 分钟）：

```bash
nohup bash scripts/run_on_node.sh tests nvol_report_bundle > ~/b2l_logs/nvol_bundle.log 2>&1 &
cat /scratch/$USER/b2l/logs/node/STATUS
```

完成后将同步进仓库的小文件提交并推送到 `feat/temporal-nvol-flow`：

```bash
git status
git add results/exp_nvol/sub-01/ metadata/sub-01/stage1_audit.json
git commit -m "Results: nvol_v3_method4 200-test Thought2Text eval, Gate 4 stats, qualitative images & single-sample trace"
git push origin feat/temporal-nvol-flow
```

---

## 输出目录约定

- 完整向量与权重（留在 `$B2L_ROOT`）：
  - `$B2L_ROOT/data/features/clip_vitl14_l{4,8,10,12,14,18,22,24}_{train,test}.npy`、`_text_*.npy`
  - `$B2L_ROOT/checkpoints/exp_nvol/sub-01/nvol_v1/{gate1,gate2,gate3}/`
- 小体积报告与 CSV（`collect` 自动同步进仓库 `results/exp_nvol/sub-01/<tag>/`）：
  - `gate1/{gate1_report.md, matrix.csv, summary.json}`
  - `gate2/{gate2_report.md, bridge_metrics.csv, summary.json}`
  - `gate3/{gate3_report.md, group_metrics.csv, val_captions.csv, summary.json}`
  - `gate4/{gate4_report.md, gate4_extended_report.md, causal_captions.csv, per_sample_metrics.csv, paired_stats.json, summary.json}`
  - `test_eval/{final_report.md, metrics_table.md, paired_stats.md, paired_stats.json, per_caption.csv, test_captions.csv, test_retrieval.md, test_retrieval.csv, summary.json, gate4/*}`
  - `report_assets/{qual_manifest.json, qual_images/*.jpg, trace/trace_sample.npz, trace/trace_sample.json, trace/trace_image.jpg, trace/stage1_audit.json}`
