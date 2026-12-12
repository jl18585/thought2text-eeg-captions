#!/usr/bin/env python
"""Build `notebooks/trace_one_eeg_to_caption.ipynb` tracing one real unseen test sample (`#112 meatloaf`)
end-to-end from raw 80-rep EEG waveform to step-by-step Qwen2.5-7B caption decoding."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
NB_PATH = REPO / "notebooks" / "trace_one_eeg_to_caption.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


cells = [
    md(r"""
# 单样本端到端全链路追踪：从真实 EEG 波形到视觉描述（`feat/temporal-nvol-flow`）

本 Notebook 固定 **THINGS-EEG2 (`sub-01`) 独立测试集** 中的一条真实零样本（训练时从未见过的概念）样本——**`cond_idx = 112`（`meatloaf`）**，严格按我们最终模型 `nvol_v3_method4`（复用 `nvol_v2_soft_nvol` Gate 1/2 checkpoint）的前向计算顺序，逐步展示：
1. **每一步真实的张量形状**（从原始 80 次重复 EEG `(80, 63, 250)` 到 LLM 输入 `(1, 52, 3584)` 与逐 token 词表分布 `(1, 152064)`）；
2. **一个或多个可解释的中间结果与可视化**（ERP 降噪、学到的软时间门控、电极能量、200-way 检索排名、12 步 Heun Rectified Flow 轨迹、16 个双流 Soft Prompt 结构、每步 Top-5 token 概率与熵）；
3. **当前结果如何进入下一步**，并在最终解码阶段并列对比 **真实图像特征上限（`G3-0`）**、**EEG 流匹配双流（`G3-4`，Ours）**、**无训练 Recentered 对照（`G3-4_recentered`）** 与 **打乱 EEG 空对照（`G3-6`）**。

> **数据来源**：全部数值与张量均直接来自 NYU HPC 集群实测导出的真实推理轨迹包 `results/exp_nvol/sub-01/nvol_v3_method4/report_assets/trace/{trace_sample.npz, trace_sample.json, trace_image.jpg}`，无任何合成数据。
"""),

    md(r"""
## Step 0：加载真实单样本轨迹包与刺激原图

- **原始输入**：被试 `sub-01` 观看测试集第 112 号图片（概念 `meatloaf`，80 次重复 RSVP 刺激，63 电极、250 Hz、刺激后 `0–996 ms` 共 250 个采样点）。
- **如何进入下一步**：加载原始多试次 EEG、平均波形、电极名称和对应参考描述，准备进入阶段①②的预处理与试次平均。
"""),

    code(r"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# 自动定位仓库根目录（无论从 notebooks/ 还是仓库根目录运行）
REPO = Path.cwd().resolve()
if not (REPO / "results").exists():
    REPO = REPO.parent
TRACE_DIR = REPO / "results/exp_nvol/sub-01/nvol_v3_method4/report_assets/trace"

meta = json.loads((TRACE_DIR / "trace_sample.json").read_text())
npz = np.load(TRACE_DIR / "trace_sample.npz")
img = Image.open(TRACE_DIR / "trace_image.jpg").convert("RGB")

print(f"Split / Cond ID : {meta['split']} / cond_idx={meta['cond_idx']} (unseen concept: {meta['concept']!r})")
print(f"Reference Caption: {meta['reference_caption']!r}")
print(f"EEG Geometry    : {meta['n_reps_total']} reps x {meta['n_channels']} channels x {meta['n_times_raw']} timepoints (250 Hz)")
print(f"NPZ archive size: {meta['npz_size_mb']} MB | keys loaded: {len(npz.files)}")

# 全链路张量形状总览表
roadmap = pd.DataFrame([
    ("Step 1", "Raw Test EEG Trials", f"({meta['n_reps_total']}, 63, 250)", "(1, 1, 63, 150)", "80-rep平均 + 训练集channel_zscore + 截取0-600ms"),
    ("Step 2", "Gate 1 SoftTemporalGate (Early/Late)", "(1, 1, 63, 150)", "(1, 1, 63, 150)", "逐点乘以归一化软门控权重 g(t)∈[0.1,1.0]"),
    ("Step 3", "Gate 1 TSConv + Projector (L10/L14)", "(1, 1, 63, 150)", "(1, 1024) x 2", "时间卷积→池化(16)→空间卷积(63→1)→Flatten(640)→单位归一化"),
    ("Step 4", "Gate 1 200-way Zero-Shot Retrieval", "(1, 1024) @ (1024, 200)", "(200,) scores", "验证语义可读性，暴露模态几何鸿沟(cos=0.41 vs 0.65+)"),
    ("Step 5a", "Gate 2 Conditional Rectified Flow", "noise (4,1024) | c (1,1024)", "v_hat (1, 1024) + unc", "12步Heun ODE从高斯噪声传输至CLIP视觉流形"),
    ("Step 5b", "Gate 2 Two-Stage VisualNVOLBridge", "v_hat_l14 (1, 1024)", "v_hat_final (1, 768)", "视觉侧去噪桥接至文本对齐空间 final_768"),
    ("Step 6", "Gate 3 Frozen DualStreamAdapter", "(1,1024) + (1,768)", "soft_prompt (1, 16, 3584)", "8 Mid + 8 High = 16 soft tokens，零EEG微调"),
    ("Step 7", "Frozen Qwen2.5-7B-Instruct Decode", "inputs_embeds (1, 52, 3584)", "Caption tokens (10 toks)", "拼接[24 pre + 16 soft + 12 post]，自回归贪心解码"),
], columns=["Step", "Module", "Input Shape", "Output Shape", "Core Operation"])
display(roadmap)

fig, ax = plt.subplots(figsize=(3.6, 3.6))
ax.imshow(img)
ax.axis("off")
ax.set_title(f"Stimulus #{meta['cond_idx']}: {meta['concept']}\nRef: {meta['reference_caption']}", fontsize=8.8, pad=6)
plt.tight_layout()
plt.show()
"""),

    md(r"""
## Step 1：原始脑电波形、80 次试次平均降噪与 `0–600 ms` 窗口整理

- **张量变化**：
  - 原始测试脑电：`(80, 63, 250)`（本导出包存有前 8 次单试次 `eeg_raw_trials_subset (8, 63, 250)`、完整 80 次均值 `eeg_avg (63, 250)` 与试次间标准差 `eeg_trial_std (63, 250)`）。
  - 经试次平均 $\rightarrow$ `(1, 1, 63, 250)` $\rightarrow$ 使用**仅在训练集上统计的逐通道均值/标准差**做 `channel_zscore` 并截取视觉诱发主窗 `0–600 ms` $\rightarrow$ **`(1, 1, 63, 150)`**。
- **可解释结果**：在枕叶视觉皮层代表电极 `Oz` 上，单试次 EEG 充满背景噪声（标准差显著大于信号幅值），而 80 次平均后清晰的视觉诱发电位（ERP）立刻浮现（`P1 ~100 ms`、`N1/N170 ~170 ms`、`N400 ~400 ms`），信噪比大幅提升。
- **如何进入下一步**：整理好的 `(1, 1, 63, 150)` 张量将同时送入 Gate 1 的 **Early（中层视觉流）** 与 **Late（高层语义流）** 两条软门控编码器。
"""),

    code(r"""
times_ms = npz["times"] * 1000.0
eeg_avg = npz["eeg_avg"]                   # (63, 250)
eeg_std = npz["eeg_trial_std"]             # (63, 250)
trials_sub = npz["eeg_raw_trials_subset"].astype(np.float32)  # (8, 63, 250)
ch_names = meta["ch_names"]

oz_idx = ch_names.index("Oz") if "Oz" in ch_names else 61
snr_gain_theoretical = np.sqrt(meta["n_reps_total"])
rms_single = float(np.sqrt(np.mean(trials_sub[:, oz_idx, :150] ** 2)))
rms_avg = float(np.sqrt(np.mean(eeg_avg[oz_idx, :150] ** 2)))
print(f"Raw single-trial subset shape : {trials_sub.shape} (out of {meta['n_reps_total']} trials)")
print(f"80-rep averaged EEG shape     : (1, 1, {eeg_avg.shape[0]}, {eeg_avg.shape[1]}) -> sliced 0-600ms: (1, 1, 63, 150)")
print(f"Electrode Oz (idx={oz_idx}) RMS: single-trial={rms_single:.3f}, 80-rep avg={rms_avg:.3f}, theoretical SNR gain=sqrt(80)={snr_gain_theoretical:.2f}x")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Left: Single trials vs 80-rep averaged ERP on Oz
for k in range(trials_sub.shape[0]):
    ax1.plot(times_ms, trials_sub[k, oz_idx], color="#A0AEC0", alpha=0.45, lw=0.8,
             label="Single trials (first 8 of 80)" if k == 0 else None)
ax1.plot(times_ms, eeg_avg[oz_idx], color="#1B365D", lw=2.3, label="80-rep averaged ERP (Oz)")
ax1.axvspan(0, 600, color="#EBF8FF", alpha=0.55, zorder=0, label="Gate 1 input window (0-600 ms)")
for x_erp, lab in ((100, "P1"), (170, "N1/N170"), (400, "N400")):
    ax1.axvline(x_erp, color="#C53030", ls=":", lw=0.9)
    ax1.text(x_erp + 8, ax1.get_ylim()[1] * 0.85, lab, color="#C53030", fontsize=8)
ax1.set_xlim(0, 996)
ax1.set_xlabel("Time Post-Stimulus Onset (ms)")
ax1.set_ylabel("Preprocessed EEG Amplitude")
ax1.set_title(f"(a) Trial Averaging Denoising on Visual Electrode Oz (#{meta['cond_idx']} {meta['concept']})")
ax1.legend(loc="lower right", fontsize=7.8)

# Right: 63-channel x 600ms ERP heatmap
im = ax2.imshow(eeg_avg[:, :150], aspect="auto", cmap="RdBu_r",
                extent=[0, 600, 63, 0], vmin=-np.percentile(np.abs(eeg_avg[:, :150]), 98),
                vmax=np.percentile(np.abs(eeg_avg[:, :150]), 98))
occ_start = ch_names.index("PO7") if "PO7" in ch_names else 55
ax2.axhline(occ_start, color="#1A202C", ls="--", lw=1.0)
ax2.text(15, occ_start + 5.5, "Occipital / Parieto-Occipital (PO7..O2)", color="#1A202C", fontsize=7.8,
         bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
cbar.set_label("Amplitude")
ax2.set_xlabel("Time (ms, 0-600 ms = 150 pts)")
ax2.set_ylabel("EEG Channel Index (0=Fp1 ... 62=O2)")
ax2.set_title("(b) 63-Channel x 150-Point Averaged EEG Matrix")
plt.tight_layout()
plt.show()
"""),

    md(r"""
## Step 2：Gate 1(a) 可学习软时间门控（`SoftTemporalGate`）

- **张量变化**：`(1, 1, 63, 150)` $\odot\, \tilde{g}(t)$ $\rightarrow$ **`(1, 1, 63, 150)`**（其中 $\tilde{g}(t) = g(t)/\text{mean}(g)$ 保证 RMS 能量守恒）。
- **设计动机**：`nvol_v1` 硬裁剪时间窗导致 `early→L10` Top-5 比全窗低 7.3 个百分点；`nvol_v2_soft_nvol` 改为全窗输入 + 可学习软门控（Early 先验 `48–220 ms`、Late 先验 `200–560 ms`，底噪下限 `0.10`），既实现时间特化又保留全试次上下文。
- **如何进入下一步**：加权后的 `gated_early (1,1,63,150)` 与 `gated_late (1,1,63,150)` 分别进入各自独立的 `TSConvEncoder`。
"""),

    code(r"""
t600 = times_ms[:150]
w_e = npz["g1_early__l10__soft_gate_weights"]
p_e = npz["g1_early__l10__soft_gate_prior"]
w_l = npz["g1_late__l14__soft_gate_weights"]
p_l = npz["g1_late__l14__soft_gate_prior"]
g_e = npz["g1_early__l10__gated_eeg"]   # (63, 150)
g_l = npz["g1_late__l14__gated_eeg"]    # (63, 150)

print(f"Early soft gate shape: {w_e.shape} | mean in 48-220ms={w_e[12:55].mean():.3f}, outside={np.concatenate([w_e[:12], w_e[55:]]).mean():.3f}")
print(f"Late  soft gate shape: {w_l.shape} | mean in 200-560ms={w_l[50:140].mean():.3f}, outside={np.concatenate([w_l[:50], w_l[140:]]).mean():.3f}")
print(f"Gated EEG tensor shape -> Early: (1, 1, {g_e.shape[0]}, {g_e.shape[1]}), Late: (1, 1, {g_l.shape[0]}, {g_l.shape[1]})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.6))
ax1.plot(t600, p_e, color="#2B6CB0", ls="--", alpha=0.45, lw=1.2, label="Early prior (48-220 ms)")
ax1.plot(t600, w_e, color="#2B6CB0", lw=2.3, label="Learned Early g(t) -> L10")
ax1.plot(t600, p_l, color="#0D9488", ls="--", alpha=0.45, lw=1.2, label="Late prior (200-560 ms)")
ax1.plot(t600, w_l, color="#0D9488", lw=2.3, label="Learned Late g(t) -> L14")
ax1.set_xlim(0, 600); ax1.set_ylim(0.25, 1.02)
ax1.set_xlabel("Time (ms)"); ax1.set_ylabel("Gate Weight g(t)")
ax1.set_title("(a) Learned Soft Temporal Gates vs. Neurophysiological Priors")
ax1.legend(loc="lower right", fontsize=7.6)

ax2.plot(t600, g_e[oz_idx], color="#2B6CB0", lw=1.8, label="Early-gated Oz (emphasizes P1/N1)")
ax2.plot(t600, g_l[oz_idx], color="#0D9488", lw=1.8, alpha=0.85, label="Late-gated Oz (emphasizes 200-560ms)")
ax2.set_xlim(0, 600)
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Z-scored Gated Amplitude (Oz)")
ax2.set_title("(b) Resulting Dual-Stream Gated Waveforms on Oz")
ax2.legend(loc="lower right", fontsize=7.8)
plt.tight_layout()
plt.show()
"""),

    md(r"""
## Step 3：Gate 1(b) NICE-EEG `TSConv` 时空特征提取与电极空间激活

- **逐层真实张量形状**（两条流结构完全一致，因采用 `AdaptiveAvgPool2d((63, 16))`）：
  - 输入 `(1, 1, 63, 150)` $\xrightarrow{\text{Conv2d}(1\to40,\ 1\times25)}$ `(1, 40, 63, 126)` $\xrightarrow{\text{AdaptiveAvgPool + BN + ELU}}$ `(1, 40, 63, 16)` $\xrightarrow{\text{SpatialConv}(40\to40,\ 63\times1) + \text{1×1 Conv}}$ `(1, 40, 1, 16)` $\xrightarrow{\text{Flatten}}$ `(1, 640)` $\xrightarrow{\text{EEGProjector + L2 Norm}}$ **`(1, 1024)`**。
- **可解释结果**：时间卷积后各通道的平均绝对激活能量高度集中在 **枕叶/顶枕视觉皮层（`O1 / Oz / O2 / PO7 / PO8 / P7 / P8`）**，与人类腹侧视觉通路的生理先验高度吻合！
- **如何进入下一步**：展平后的 `640` 维时空特征经残差 `EEGProjector` 与单位球面归一化得到 `z_early_l10 (1, 1024)` 和 `z_late_l14 (1, 1024)`，首先接受 200-way 检索检验（Step 4），再作为条件向量送入 Gate 2 流形桥接（Step 5）。
"""),

    code(r"""
g1_e = meta["gate1"]["early__l10"]
print("Exact Gate 1 (`early__l10`) layer-by-layer tensor shapes:")
for k, v in g1_e["shapes"].items():
    print(f"  {k:26s}: {tuple(v)}")
print(f"Pre-normalization Projector L2 norm: {g1_e['z_raw_norm']:.2f} -> unit-normalized L2 norm: {np.linalg.norm(npz['g1_early__l10__z_unit']):.4f}")

ch_energy = npz["g1_early__l10__temporal_conv_ch_energy"]  # (63,)
spat_map = npz["g1_early__l10__spatial_feature_map"]      # (40, 16)
top8_ch = np.argsort(-ch_energy)[:8]
print("Top-8 most active electrodes after temporal conv:", [(ch_names[i], round(float(ch_energy[i]), 3)) for i in top8_ch])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
colors_ch = ["#C53030" if (ch_names[i].startswith(("O", "PO")) or i in top8_ch) else "#4A5568" for i in range(63)]
ax1.bar(np.arange(63), ch_energy, color=colors_ch, width=0.8)
ax1.set_xticks(np.arange(0, 63, 4))
ax1.set_xticklabels([ch_names[i] for i in range(0, 63, 4)], rotation=45, ha="right", fontsize=7.5)
ax1.set_ylabel("Mean |Activation| after TempConv")
ax1.set_title("(a) 63-Electrode Activation Energy (Red = Occipital/Top-8)")

im = ax2.imshow(spat_map, aspect="auto", cmap="viridis")
cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
cbar.set_label("Feature value")
ax2.set_xlabel("Pooled Temporal Token Index (0..15 across 0-600 ms)")
ax2.set_ylabel("Spatial-Temporal Filter (0..39)")
ax2.set_title("(b) Post-SpatialConv Feature Map (40 x 16 -> Flatten 640)")
plt.tight_layout()
plt.show()
"""),

    md(r"""
## Step 4：Gate 1(c) 200-way 零样本检索与 NVOL 神经可见度诊断

- **张量运算**：将单位化 EEG 向量 `(1, D)` 与 200 张未见测试图的单位化 CLIP 特征 `(200, D)` 做内积得到 `(200,)` 余弦相似度（及 CSLS 去 hubness 分数）。
- **可解释结果**：
  1. 在本样本（`#112 meatloaf`）上，`early__l10`、`late__l14` 和 `full__final_768` **全部排在第 1 / 200 名（Rank 1）**，且 Top-5 候选项几乎全是食物（`meatloaf`, `popcorn`, `omelet`, `pepper1`, `seed`, `hamburger`）！
  2. **NVOL 效应直观可见**：`early__l10` 的真图余弦为 **`0.4091`**（比第 2 名 `popcorn` 的 `0.2855` 高出 `+0.124` 的巨大间隔！），而 `full__final_768` 的余弦仅有 **`0.2066`**（几乎腰斩）。
  3. **模态几何鸿沟（为什么不能直接送进图片 Adapter）**：即便排名第 1，原始对比向量 `z_early` 与真实 CLIP `L10` 向量的余弦仍只有 `0.409`，远低于真实图片流形内部的几何位置（均值基线余弦已达 `0.614`）——因此必须经过 **Gate 2 流形桥接**！
"""),

    code(r"""
for k in ("early__l10", "late__l14", "full__final_768"):
    g = meta["gate1"][k]
    t5 = ", ".join([f"{x['concept']}({x['sim']:.3f})" for x in g["top10_raw"][:5]])
    print(f"{k:16s} | cos={g['cos_to_true']:.4f} | Rank Raw={g['rank_raw']}/{g['pool_size']} | Rank CSLS={g['rank_csls']}/{g['pool_size']} | Top-5: {t5}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.8))
top10_e = meta["gate1"]["early__l10"]["top10_raw"][::-1]
y_pos = np.arange(len(top10_e))
cols_bar = ["#0D9488" if x["is_true"] else "#90CDF4" for x in top10_e]
ax1.barh(y_pos, [x["sim"] for x in top10_e], color=cols_bar)
ax1.set_yticks(y_pos)
ax1.set_yticklabels([f"#{x['rank']} {x['concept']}" + ("  [TRUE]" if x["is_true"] else "") for x in top10_e], fontsize=8.3)
ax1.set_xlabel("Cosine Similarity z_eeg · y_clip_l10")
ax1.set_title("(a) Gate 1 `early__l10` 200-Way Retrieval Top-10 (Rank 1 / 200!)")
for yi, x in zip(y_pos, top10_e):
    ax1.text(x["sim"] + 0.006, yi, f"{x['sim']:.3f}", va="center", fontsize=7.6)
ax1.set_xlim(0, 0.49)

# Right: Compare similarity distribution & true cosine across L10 vs L14 vs final_768
for k, col, lab in (
    ("early__l10", "#2B6CB0", "Early -> L10 (cos=0.409)"),
    ("late__l14", "#0D9488", "Late -> L14 (cos=0.332)"),
    ("full__final_768", "#D97706", "Full -> final_768 (cos=0.207)"),
):
    s = npz[f"g1_{k}__sim_raw"]
    ax2.hist(s, bins=24, alpha=0.35, color=col, density=True, label=lab)
    ax2.axvline(meta["gate1"][k]["cos_to_true"], color=col, lw=2.2, ls="--")
ax2.set_xlabel("Cosine Similarity across 200 Test Candidates")
ax2.set_ylabel("Density")
ax2.set_title("(b) True-Image Score vs. 199 Distractors (NVOL Gap: L10 >> final_768)")
ax2.legend(fontsize=7.8)
plt.tight_layout()
plt.show()
"""),

    md(r"""
## Step 5：Gate 2 条件 Rectified Flow（12 步 Heun ODE）与两阶段 `VisualNVOLBridge`

- **张量变化**：
  - **Mid 流（`Early → L10`）**：条件 `z_early (1, 1024)` + 4 组初始高斯噪声 `x_0 (4, 1024)` $\xrightarrow{\text{12-step Heun ODE}}$ 4 粒子终点平均归一化 $\rightarrow$ **`v̂_mid (1, 1024)`**（同时产出不确定度 `unc = 0.245`）。
  - **High 流（`Late → L14 → final_768` 两阶段桥接）**：条件 `z_late (1, 1024)` $\xrightarrow{\text{12-step Heun ODE}}$ **`v̂_l14 (1, 1024)`**（`unc = 0.139`）$\xrightarrow{\text{VisualNVOLBridge (1024}\to\text{768)}}$ **`v̂_final (1, 768)`**。
- **可解释结果**：
  - 12 步 ODE 把 4 个完全随机的高斯粒子从 `t=0`（余弦 `≈ 0`）沿直线速度场平滑推入目标 CLIP 视觉流形：Mid `L10` 余弦从 **`0.409 → 0.859`**（远超均值基线 `0.614`），High-NVOL `L14` 余弦从 **`0.332 → 0.882`**（远超均值基线 `0.742`）！
  - 经视觉侧 `VisualNVOLBridge` 升级到 `final_768` 后，EEG 预测余弦高达 **`0.7934`**，几乎追平干净图像特征经同一桥接器的上限（`0.7997`），且显著高于无训练 `Recentered`（`0.7596`）与确定性 `MapHead`（`0.7143`）！
- **如何进入下一步**：现在 `v̂_mid (1, 1024)` 与 `v̂_final (1, 768)` 都已经稳稳落在真实 CLIP 图片流形内部，可以直接**零微调**喂给仅在图片特征上训练好的冻结 `DualStreamAdapter`！
"""),

    code(r"""
g2 = meta["gate2"]
print("=== Gate 2 Manifold Bridging Summary (#112 meatloaf) ===")
print(f"Mid  (Early -> L10)          : raw={g2['mid']['cos_raw']:.4f} | mean_base={g2['mid']['cos_mean_baseline']:.4f} | recentered={g2['mid']['cos_recentered']:.4f} | map={g2['mid']['cos_map_rescaled']:.4f} | Flow(M=4)={g2['mid']['cos_flow']:.4f} (unc={g2['mid']['uncertainty']:.3f})")
print(f"High-NVOL (Late -> L14)      : raw={g2['high_nvol']['cos_raw']:.4f} | mean_base={g2['high_nvol']['cos_mean_baseline']:.4f} | recentered={g2['high_nvol']['cos_recentered']:.4f} | map={g2['high_nvol']['cos_map_rescaled']:.4f} | Flow(M=4)={g2['high_nvol']['cos_flow']:.4f} (unc={g2['high_nvol']['uncertainty']:.3f})")
print(f"Final-768 (VisualNVOLBridge) : Flow+Bridge={g2['high_final_768']['cos_flow_via_bridge']:.4f} | Recentered+Bridge={g2['high_final_768']['cos_recentered_via_bridge']:.4f} | Map+Bridge={g2['high_final_768']['cos_map_via_bridge']:.4f} | Oracle Clean Img Bridge={g2['high_final_768']['cos_oracle_bridge']:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 3.8))
t_ode = npz["ode_mid_t"]
for m_i in range(npz["ode_mid_cos_to_true"].shape[0]):
    ax1.plot(t_ode, npz["ode_mid_cos_to_true"][m_i], color="#63B3ED", alpha=0.65, lw=1.1,
             label="Mid L10 particles (M=4)" if m_i == 0 else None)
    ax1.plot(t_ode, npz["ode_hn_cos_to_true"][m_i], color="#4FD1C5", alpha=0.65, lw=1.1,
             label="High L14 particles (M=4)" if m_i == 0 else None)
ax1.plot(t_ode, npz["ode_mid_mean_dir_cos"], color="#1B365D", lw=2.5, marker="o", ms=3.5, label="Mid L10 mean dir (end=0.859)")
ax1.plot(t_ode, npz["ode_hn_mean_dir_cos"], color="#0D9488", lw=2.5, marker="s", ms=3.5, label="High L14 mean dir (end=0.882)")
ax1.axhline(g2["mid"]["cos_mean_baseline"], color="#1B365D", ls=":", lw=1.0, label="L10 mean-vector baseline (0.614)")
ax1.axhline(g2["high_nvol"]["cos_mean_baseline"], color="#0D9488", ls=":", lw=1.0, label="L14 mean-vector baseline (0.742)")
ax1.set_xlabel("Rectified Flow ODE Time t (12 Heun Steps: Noise -> Visual Manifold)")
ax1.set_ylabel("Cosine Similarity to True CLIP Vector")
ax1.set_title("(a) 12-Step Heun ODE Transport Trajectories (M=4 Particles)")
ax1.legend(loc="lower right", fontsize=7.1)

# Right: Bar comparison across methods in final_768 space
cats = ["Gate 1 Raw\n(full->final)", "MapHead\n+Bridge", "Recentered\n+Bridge", "Rectified Flow\n+Bridge (Ours)", "Oracle Clean\nImg Bridge"]
vals = [
    meta["gate1"]["full__final_768"]["cos_to_true"],
    g2["high_final_768"]["cos_map_via_bridge"],
    g2["high_final_768"]["cos_recentered_via_bridge"],
    g2["high_final_768"]["cos_flow_via_bridge"],
    g2["high_final_768"]["cos_oracle_bridge"],
]
cols = ["#A0AEC0", "#D97706", "#2B6CB0", "#0D9488", "#6B46C1"]
bars = ax2.bar(np.arange(len(cats)), vals, color=cols, width=0.58)
for b, v in zip(bars, vals):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
ax2.set_xticks(np.arange(len(cats)))
ax2.set_xticklabels(cats, fontsize=8.0)
ax2.set_ylim(0, 0.94)
ax2.set_ylabel("Cosine to True CLIP final_768")
ax2.set_title("(b) Alignment to True CLIP final_768 Space (#112 meatloaf)")
plt.tight_layout()
plt.show()
"""),

    md(r"""
## Step 6：Gate 3 冻结双流适配器（`DualStreamAdapter`）与 16 个 Soft Prompt Tokens

- **张量变化**：
  - `v̂_mid (1, 1024)` $\xrightarrow{\text{mid\_proj}}$ `(1, 8, 3584)`（Token 0–7：早期中层视觉流）
  - `v̂_final (1, 768)` $\xrightarrow{\text{high\_proj}}$ `(1, 8, 3584)`（Token 8–15：晚期高层语义流）
  - 拼接 $\rightarrow$ `soft_prompt (1, 16, 3584)`，插入固定对话提示词 `[24 pre tokens] + [16 soft tokens] + [12 post tokens]` $\rightarrow$ 冻结 `Qwen2.5-7B-Instruct` 的输入嵌入张量 **`inputs_embeds: (1, 52, 3584)`**。
- **可解释结果**：
  - EEG 生成的 16 个 soft token 的 L2 范数与真实图片生成的 16 个 soft token 高度贴合（围绕 LLM 词表嵌入中位数范数 `0.859` 波动），无数值爆炸或塌缩；
  - 16×16 跨模态余弦矩阵的对角线高亮显示：**EEG 经 Flow + NVOLBridge 产生的 16 个 soft token 与真实图像特征产生的对应位置 token 高度对齐**（尤其是对角线 `Mid 0..7` 与 `High 8..15` 一一对应）！
- **如何进入下一步**：`(1, 52, 3584)` 的 `inputs_embeds` 直接送入全参数冻结的 `Qwen2.5-7B-Instruct` 启动自回归贪心解码。
"""),

    code(r"""
g3 = meta["gate3"]
norms_eeg = npz["soft_norms_eeg"]            # (16,)
norms_img = npz["soft_norms_img"]            # (16,)
cross_cos = npz["soft_cross_cos_eeg_img"]    # (16, 16)
diag_cos = np.diag(cross_cos)

print(f"DualStreamAdapter output shape : {tuple(g3['soft_prompt_shape'])} (8 Mid L10 + 8 High final_768)")
print(f"Prompt layout                  : {g3['prompt']['n_pre_tokens']} pre + 16 soft + {g3['prompt']['n_post_tokens']} post = {g3['prompt']['n_pre_tokens'] + 16 + g3['prompt']['n_post_tokens']} tokens")
print(f"LLM inputs_embeds shape        : {tuple(g3['decoding']['G3-4_disentangled_dual']['inputs_embeds_shape'])}")
print(f"LLM vocab embedding median norm: {g3['embed_norm_median']:.4f}")
print(f"Matched-slot EEG vs Img cosine : Mid(0..7) mean={diag_cos[:8].mean():.3f}, High(8..15) mean={diag_cos[8:].mean():.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.9))
idx16 = np.arange(16)
ax1.plot(idx16, norms_img, color="#6B46C1", marker="o", lw=2.0, label="Image Upper Bound soft tokens (G3-0)")
ax1.plot(idx16, norms_eeg, color="#0D9488", marker="s", lw=2.0, label="EEG Flow Dual-Stream soft tokens (G3-4)")
ax1.axhline(g3["embed_norm_median"], color="#C53030", ls="--", lw=1.2, label=f"Qwen2.5-7B vocab median norm ({g3['embed_norm_median']:.2f})")
ax1.axvline(7.5, color="#4A5568", ls=":", lw=1.2)
ax1.text(3.5, ax1.get_ylim()[1] * 0.96, "Mid Stream (0..7)", ha="center", va="top", fontsize=8, color="#2B6CB0", fontweight="bold")
ax1.text(11.5, ax1.get_ylim()[1] * 0.96, "High Stream (8..15)", ha="center", va="top", fontsize=8, color="#0D9488", fontweight="bold")
ax1.set_xticks(idx16)
ax1.set_xlabel("Soft Prompt Token Slot (0..15)")
ax1.set_ylabel("L2 Norm in Qwen 3584-d Space")
ax1.set_title("(a) Soft Prompt Token Norms: EEG vs. True Image")
ax1.legend(loc="lower right", fontsize=7.5)

im = ax2.imshow(cross_cos, cmap="coolwarm", vmin=-0.5, vmax=1.0)
ax2.axhline(7.5, color="black", lw=1.0); ax2.axvline(7.5, color="black", lw=1.0)
cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
cbar.set_label("Cosine(EEG token i, Image token j)")
ax2.set_xticks(range(0, 16, 2)); ax2.set_yticks(range(0, 16, 2))
ax2.set_xlabel("True Image Soft Token Index (G3-0)")
ax2.set_ylabel("EEG Soft Token Index (G3-4)")
ax2.set_title(f"(b) Cross-Modal Soft Token Alignment (Diag Mean: Mid={diag_cos[:8].mean():.2f}, High={diag_cos[8:].mean():.2f})")
plt.tight_layout()
plt.show()
"""),

    md(r"""
## Step 7：冻结 Qwen2.5-7B-Instruct 逐词自回归解码（Top-5 概率与预测熵）及四组对照

- **张量变化**：每一步 $t$ 将当前序列 `(1, 52 + t, 3584)` 送入冻结 LLM，取末位 logits `(1, 152064)` 经 `softmax` 贪心选出概率最高的 token，查表获得 `(1, 1, 3584)` 词向量拼回上下文，直至产出结束符 `<|im_end|>`。
- **可解释结果（四组同一样本严格对照）**：
  - **参考描述（Ground Truth）**：`"A meatloaf with spinach and tomato sauce on a plate."`
  - **图像特征上限（`G3-0_upper_image`）**：`"A meatloaf on a plate."`
  - **EEG 流匹配双流（`G3-4_disentangled_dual`, Ours）**：显式无缓存逐词轨迹输出 **`"A hearty meatloaf with gravy and vegetables."`**（批量 `generate()` 带 KV-cache 输出 `"A meatloaf on a plate."`——再次验证 `docs/stages.md` 记录的 `bfloat16` 细微舍入差异，且**两种实现都准确说出了未见测试概念 `meatloaf`**！第 2–4 步 `P(' meat')=0.397 → P('lo')=0.958 → P('af')=1.000` 清晰锁定核心概念，并还原了配菜与酱汁语义！）。
  - **EEG 无训练 Recentered 对照（`G3-4_recentered`）**：`"A platter of lasagna with a garnish of parsley."`（同属烘焙肉类料理但错成 `lasagna`，对应 Step 5 中其 `final_768` 余弦 `0.760` 低于 Flow 的 `0.793`）。
  - **打乱 EEG 空对照（`G3-6_shuffled_control`，换成了 `turkey` 的 EEG）**：`"A wild mustang rides in a pickup truck."`（彻底偏离食物语义，证明正确生成完全来自本样本 EEG 信号而非语言先验）。
"""),

    code(r"""
dec = meta["gate3"]["decoding"]
cmp_rows = []
for k, label in (
    ("G3-0_upper_image", "Image Upper Bound (G3-0)"),
    ("G3-4_disentangled_dual", "EEG Flow Dual-Stream (G3-4, Ours)"),
    ("G3-4_recentered", "EEG Recentered Dual (G3-4_rec)"),
    ("G3-6_shuffled_control", "Shuffled EEG Null Control (G3-6)"),
):
    d = dec[k]
    mean_ent = float(np.mean([s["entropy_nats"] for s in d["steps"]]))
    mean_p = float(np.mean([s["chosen_prob"] for s in d["steps"]]))
    cmp_rows.append({
        "Condition": label,
        "Generated Caption": d["caption"],
        "Tokens": d["n_tokens"],
        "Stop Reason": d["stop_reason"],
        "Mean P(chosen)": round(mean_p, 3),
        "Mean Entropy (nats)": round(mean_ent, 2),
    })
display(pd.DataFrame(cmp_rows))

# 展示 G3-4_disentangled_dual 每一步 Top-5 候选词与概率
steps_g4 = dec["G3-4_disentangled_dual"]["steps"]
step_table = pd.DataFrame([
    {
        "Step": s["step"],
        "Chosen Token": repr(s["chosen_token"]),
        "P(chosen)": s["chosen_prob"],
        "Entropy (nats)": s["entropy_nats"],
        "Top-5 Candidates (token: prob)": " | ".join([f"{x['token'].strip() or repr(x['token'])}:{x['prob']:.2f}" for x in s["top5"]]),
    }
    for s in steps_g4
])
display(step_table)

# 可视化 G3-4 与 G3-0 逐步置信度与预测熵
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

# Left: Step-by-step Top-5 probability matrix for G3-4
mat_p = np.array([[x["prob"] for x in s["top5"]] for s in steps_g4]).T  # (5, n_steps)
im = ax1.imshow(mat_p, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
for r in range(5):
    for c, s in enumerate(steps_g4):
        tok_s = s["top5"][r]["token"].replace("<|im_end|>", "<EOS>").strip()
        pv = s["top5"][r]["prob"]
        ax1.text(c, r, f"{tok_s[:7]}\n{pv:.2f}", ha="center", va="center",
                 fontsize=6.5, color="white" if pv > 0.55 else "#1A202C",
                 fontweight="bold" if r == 0 else "normal")
ax1.set_yticks(range(5))
ax1.set_yticklabels([f"Top-{i+1}" for i in range(5)], fontsize=8.3)
ax1.set_xticks(range(len(steps_g4)))
ax1.set_xticklabels([f"t={s['step']}" for s in steps_g4], fontsize=8.0)
ax1.set_xlabel("Autoregressive Decoding Step (Frozen Qwen2.5-7B-Instruct)")
ax1.set_title("(a) EEG Dual-Stream (G3-4) Step-by-Step Top-5 Next-Token Probabilities")

# Right: Predictive Entropy Curve across G3-0, G3-4, G3-6
for k, col, lab in (
    ("G3-0_upper_image", "#6B46C1", "G3-0 Image Upper"),
    ("G3-4_disentangled_dual", "#0D9488", "G3-4 EEG Flow (Ours)"),
    ("G3-6_shuffled_control", "#C53030", "G3-6 Shuffled EEG"),
):
    st = dec[k]["steps"]
    ax2.plot([s["step"] for s in st], [s["entropy_nats"] for s in st], marker="o", lw=2.0, color=col, label=lab)
ax2.set_xlabel("Decoding Step t")
ax2.set_ylabel("Next-Token Entropy H(p_t) [nats]")
ax2.set_title("(b) Predictive Entropy Across Matched Decoding Conditions")
ax2.legend(fontsize=8.0)
plt.tight_layout()
plt.show()
"""),

    md("""
## 总结：单样本链路验证的关键洞察

1. **每一个阶段都可量化验证、无黑盒断层**：从 63 通道脑电的 80 次试次平均（枕叶 ERP 清晰浮现），到可学习软时间门控突出视觉诱发时段，再到 NICE-EEG `TSConv` 在枕顶叶电极捕获高区分度特征，将未见概念 `meatloaf` 精准排到 200 选 1 的 **第 1 名**；
2. **NVOL 与流形桥接是真正打通 EEG→LLM 的两把钥匙**：中层 `L10` 的神经可见度余弦（`0.409`）是最终层 `final_768`（`0.207`）的近两倍；而 Gate 2 的 12 步 Rectified Flow + 两阶段 `VisualNVOLBridge` 将余弦一路抬升至 **`0.793`**（逼近图像桥接上限 `0.800`），使冻结的双流适配器无需任何 EEG 微调即可直接吐出与真实图像一致的核心概念 **`meatloaf`**；
3. **严格的对照与诚实的工程边界**：同一套流水线换用打乱 EEG 后输出彻底偏离食物语义（`"A wild mustang rides in a pickup truck."`），换用精度稍逊的 `Recentered`（`cos=0.760`）则滑落为近邻食物 `lasagna`——直观印证了高保真流形对齐对零样本脑电语言生成的决定性作用。
"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {
    "name": "python",
    "version": "3.12",
}

with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"[nb] written -> {NB_PATH} ({len(cells)} cells)")
