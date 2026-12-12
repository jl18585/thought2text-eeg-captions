"""Slide-sized versions of the Stage 1 trace figures, drawn from the arrays the notebook exported on HPC
(talk_materials/sample476_arrays.npz). Same data as the notebook figures; larger type for projection."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
mat = sys.argv[1]
d = np.load(f"{mat}/sample476_arrays.npz"); eeg, z, v, cos_all = d["eeg"], d["z"], d["v"], d["cos_all"]
st = json.load(open(f"{mat}/sample476_stage1_stats.json"))
BLUE, GREEN, ORANGE, GREY, INK = "#1F5A8A", "#1E7A5A", "#C2540A", "#8A97A1", "#14263A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#4A5A66", "text.color": INK, "axes.labelcolor": INK, "xtick.color": "#4A5A66", "ytick.color": "#4A5A66"})

# EEG trial: channels x time
fig, ax = plt.subplots(figsize=(4.3, 2.15)); lim = np.percentile(np.abs(eeg), 99)
ax.imshow(eeg, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
ax.set_xlabel("Time sample (440, 1 kHz)"); ax.set_ylabel("Channel (128)"); ax.set_xticks([0, 200, 400]); ax.set_yticks([0, 64, 127])
fig.tight_layout(pad=0.3); fig.savefig(f"{mat}/slide_eeg.png", dpi=300); plt.close(fig)

# z against v
cos = float(z @ v / (np.linalg.norm(z) * np.linalg.norm(v))); assert abs(cos - st["cos_z_v"]) < 1e-4
own = int(np.argmin(np.abs(cos_all - cos))); rank = int((cos_all > cos_all[own]).sum()) + 1; assert rank == st["own_sketch_rank"]
big = int(np.argmax(np.abs(v))); keep = np.arange(len(v)) != big
cos_wo = float(z[keep] @ v[keep] / (np.linalg.norm(z[keep]) * np.linalg.norm(v[keep])))
fig = plt.figure(figsize=(9.1, 2.55)); gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1.1])
order = np.argsort(v); lim = np.percentile(np.abs(np.concatenate([z, v])), 99)
for row, (vec, name, col) in enumerate([(v, "v: CLIP feature of the sketch", GREEN), (z, "z: EEG vector", BLUE)]):
    ax = fig.add_subplot(gs[row, 0]); ax.imshow(vec[order][None, :], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_yticks([]); ax.set_xticks([]); ax.set_title(name, loc="left", fontsize=11, color=col, fontweight="bold", pad=3)
    if row: ax.set_xlabel("512 dimensions, sorted by v")
ax = fig.add_subplot(gs[:, 1]); m = 2.3
ax.scatter(v[keep], z[keep], s=7, alpha=0.55, color=BLUE, linewidths=0); ax.plot([-m, m], [-m, m], color="#4A5A66", lw=1, ls="--")
ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_xlabel("v, per dimension"); ax.set_ylabel("z, per dimension"); ax.spines[["top", "right"]].set_visible(False)
ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
ax.text(0.98, 0.03, f"1 dimension off scale\n(v = {v[big]:.1f}, z = {z[big]:.1f})", transform=ax.transAxes, va="bottom", ha="right", fontsize=9.5, color="#4A5A66")
ax = fig.add_subplot(gs[:, 2]); ax.hist(np.delete(cos_all, own), bins=30, color=GREY)
ax.axvline(cos_all[own], color=ORANGE, lw=2.5); ax.spines[["top", "right"]].set_visible(False)
ax.set_xlabel("cos(z, sketch of each test picture)"); ax.set_ylabel("Pictures")
ax.text(cos_all[own] - 0.008, ax.get_ylim()[1] * 0.97, "own\nsketch", color=ORANGE, ha="right", va="top", fontsize=10, fontweight="bold")
fig.tight_layout(pad=0.4, w_pad=1.2); fig.savefig(f"{mat}/slide_z_vs_v.png", dpi=300); plt.close(fig)
extra = {"largest_dim_v": float(v[big]), "largest_dim_z": float(z[big]), "cos_without_largest_dim": cos_wo, "n_cos_all": int(len(cos_all))}
json.dump(extra, open(f"{mat}/slide_fig_extra.json", "w"), indent=1); print(extra, "| cos", round(cos, 4), "rank", rank)
