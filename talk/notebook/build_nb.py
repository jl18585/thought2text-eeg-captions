"""Builds t2t_talk_materials.ipynb (markdown in Chinese, figure text in English)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Thought2Text 汇报素材 notebook

这个 notebook 为课程汇报 PPT 提取**真实**素材，分两类单元：

| 标记 | 需要什么 | 产出 |
|---|---|---|
| **[REPO]** | 只需要 `GITHUB_USER/thought2text-eeg-captions` 的 git 仓库（读取已提交的结果文件） | 示例试次的全部生成描述、Table I / II 复算、同类图片对的挑选、A–E 五组描述 |
| **[HPC]** | 还需要 `$B2L_ROOT` 下的数据集与 Stage 1 检查点（`/scratch/NETID/b2l`） | 该试次的 EEG 波形、EEG 向量 `z`、sketch 的 CLIP 向量 `v`、40 类预测概率、真实照片与 sketch |

**[HPC]** 单元在找不到数据或检查点时会打印缺什么并跳过，不会编造任何数值。所有产出写到 `talk_materials/`，最后一格打包成 `talk_materials.zip`。

内容对应汇报的两个新增部分：

1. **From one EEG trial to a caption**：复现实验（author protocol，测试集）里的一条试次，依次看 Stage 1 输出、有无 Stage 2 的描述对比、其余消融条件的描述。
2. **Two different images in one category**：A–E 五组实验（clean protocol，验证集）中，同一类别的两张真实照片，五组都分类正确的试次及其最终描述。
""")

md("## 0. 路径与读取方式")
code(r"""
import io, json, os, subprocess, sys, zipfile, shutil, tempfile, textwrap
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; import matplotlib.pyplot as plt

pd.set_option("display.max_colwidth", 200); pd.set_option("display.width", 220)

def _git_root(start: Path):
    try:
        return Path(subprocess.check_output(["git", "-C", str(start), "rev-parse", "--show-toplevel"], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        return None

# 仓库位置：环境变量 T2T_REPO，或 notebook 所在目录所属的 git 仓库
REPO = Path(os.environ.get("T2T_REPO") or _git_root(Path.cwd()) or ".").resolve()
# 公开仓库的 main 同时包含：复现结果(walkthrough)、A–E 结果(t2t_kd)、逐试次的 z–v 诊断(t2t_instance_contrastive)
REF  = os.environ.get("T2T_REF", "HEAD")
B2L_ROOT = Path(os.environ.get("B2L_ROOT", f"/scratch/{os.environ.get('USER', 'NETID')}/b2l"))
OUT = Path(os.environ.get("T2T_OUT", "talk_materials")).resolve(); OUT.mkdir(parents=True, exist_ok=True)

def git_bytes(path: str) -> bytes:
    # 直接从 git 对象里读文件，不依赖当前检出的是哪个分支
    return subprocess.check_output(["git", "-C", str(REPO), "show", f"{REF}:{path}"])
def git_csv(path, **kw):  return pd.read_csv(io.BytesIO(git_bytes(path)), **kw)
def git_json(path):       return json.loads(git_bytes(path))
def git_jsonl(path):      return [json.loads(l) for l in git_bytes(path).decode("utf-8").splitlines() if l.strip()]

commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", REF], text=True).strip()
print("repo   :", REPO); print("ref    :", REF, "->", commit[:7]); print("output :", OUT)

DATA = B2L_ROOT / "data/raw/thought2text"
HAVE_DATA = (DATA / "block/eeg_55_95_std.pth").exists() and (DATA / "images").exists()
print("dataset:", DATA, "| found" if HAVE_DATA else "| NOT found -> [HPC] cells will be skipped")
MANIFEST = {"repo_commit": commit, "ref": REF, "have_dataset": bool(HAVE_DATA), "files": {}}
def record(name, what): MANIFEST["files"][name] = what
""")

# ------------------------------------------------------------------ Part 1
md(r"""
## 1. From one EEG trial to a caption（复现实验，测试集）

### 1.1 [REPO] 选定试次与它的预测标签

`results/t2t/walkthrough/all_predictions_unified.csv` 是复现实验的逐试次总表：1,987 条测试试次 × 5 个条件 × 2 个语言模型。
仓库的 `docs/t2t_walkthrough/single_sample_trace.md` 已经追踪过三条试次（`sample_id` = 476、5、48）。汇报用 **476**：分类正确，而且五个条件的输出差别清楚。
""")
code(r"""
pred = git_csv("results/t2t/walkthrough/all_predictions_unified.csv")
pred["llm"] = pred["model"].str.split("/").str[-1]
print(pred.shape, "| trials per condition:", pred.groupby(["llm", "variant"]).size().unique())

SAMPLE_ID = 476
s = pred[pred.sample_id == SAMPLE_ID].copy()
meta = s.iloc[0][["sample_id", "subject_id", "image_id", "synset", "true_label", "pred_label", "cls_correct", "reference"]].to_dict()
meta = {k: (v.item() if hasattr(v, "item") else v) for k, v in meta.items()}
print(json.dumps(meta, indent=2, ensure_ascii=False))
assert s.pred_label.nunique() == 1   # 同一条试次在所有条件里用的是同一个预测标签
""")

md(r"""
### 1.2 [REPO] 同一条 EEG 向量的全部输出

`ALL` 与 `NO_STAGE2` 用的是同一条 `z` 和同一个预测标签，区别只在 projector：`ALL` 的 projector 先在 sketch 特征上做过 Stage 2 预训练再做 Stage 3；`NO_STAGE2` 的 projector 从随机初始化开始、只在 EEG 上训练。
其余三个条件改的是送进语言模型的输入：`ONLY_EEG` 去掉标签，`ONLY_OBJ` 去掉向量，`OBJ+RAND_EMB` 把向量换成随机向量。
""")
code(r"""
ORDER = ["ALL", "NO_STAGE2", "ONLY_EEG", "ONLY_OBJ", "OBJ+RAND_EMB"]
INPUTS = {"ALL": "EEG vector + label (Stage 2 -> Stage 3 projector)", "NO_STAGE2": "EEG vector + label (projector trained from scratch on EEG)",
          "ONLY_EEG": "EEG vector only", "ONLY_OBJ": "label only", "OBJ+RAND_EMB": "random vector + label"}
tab = s.assign(variant=pd.Categorical(s.variant, ORDER)).sort_values(["llm", "variant"])
tab["prediction"] = tab["prediction"].str.strip()
show = tab[["llm", "variant", "prediction", "rouge1", "adequacy", "exp_hit", "refuse", "prompt_leak"]].copy()
show["rouge1"] = (show.rouge1 * 100).round(1)
print("reference:", meta["reference"], "\n")
for llm, d in show.groupby("llm", sort=False):
    print(llm)
    for _, r in d.iterrows():
        print(f"  {r.variant:<13} R1={r.rouge1:5.1f} adeq={r.adequacy:.0f} | {r.prediction}")
    print()
show.insert(2, "inputs", show.variant.map(INPUTS))
show.to_csv(OUT / f"sample{SAMPLE_ID}_captions.csv", index=False)
json.dump(meta, open(OUT / f"sample{SAMPLE_ID}_meta.json", "w"), indent=2, ensure_ascii=False)
record(f"sample{SAMPLE_ID}_captions.csv", "captions of test trial for 5 conditions x 2 LLMs (repo)")
""")

md(r"""
### 1.3 [REPO] 单条试次只是例子：用全体 1,987 条复算 Table I

汇报里每个例子旁边都放对应的全体平均值，所以这里从逐试次数据把 Table I 重新算一遍，并复算“标签对 / 标签错”分层的类别命中数。
""")
code(r"""
t1 = pred.groupby(["llm", "variant"]).agg(n=("rouge1", "size"), R1=("rouge1", "mean"), Adeq=("adequacy", "mean"),
                                          Name=("exp_hit", "mean"), Ref=("refuse", "mean")).reset_index()
for c in ["R1", "Name", "Ref"]: t1[c] = (t1[c] * 100).round(1)
t1["Adeq"] = t1["Adeq"].round(2)
t1["variant"] = pd.Categorical(t1.variant, ORDER); t1 = t1.sort_values(["llm", "variant"]).reset_index(drop=True)
display(t1)
t1.to_csv(OUT / "table1_recomputed.csv", index=False); record("table1_recomputed.csv", "Table I recomputed from per-trial rows (repo)")

m_all = pred[(pred.llm == "Mistral-7B-Instruct-v0.3") & (pred.variant == "ALL")]
strat = m_all.groupby("cls_correct").exp_hit.agg(named_true_class="sum", trials="size").reset_index()
strat["percent"] = (100 * strat.named_true_class / strat.trials).round(1)
display(strat)   # 期望：标签错 3/837 = 0.4%，标签对 963/1150 = 83.7%
strat.to_csv(OUT / "label_stratified_name_hits.csv", index=False)

fig, ax = plt.subplots(figsize=(7.2, 2.8))
mm = t1[t1.llm == "Mistral-7B-Instruct-v0.3"]
ax.barh(mm.variant.astype(str)[::-1], mm.Name[::-1], color="#C2540A")
for y, v in enumerate(mm.Name[::-1]): ax.text(v + 1, y, f"{v:.1f}%", va="center")
ax.set_xlim(0, 100); ax.set_xlabel("Captions naming the true class (%), Mistral, 1,987 test trials"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig_name_hit_by_condition.png", dpi=200); plt.show()
record("fig_name_hit_by_condition.png", "true-class name hits per condition, Mistral (repo)")
""")

md(r"""
### 1.4 [HPC] Stage 1 在这条试次上的输出：EEG 波形、`z` 对 `v`、预测标签

需要数据集和 author protocol 的 Stage 1 检查点（`checkpoints/t2t/stage1/channelnet_author_seed42/best.pt`）。做三件事：

1. 取出这条试次的 EEG（`128 × 440`），画通道×时间热图；
2. 过 ChannelNet 得到 `z`（512 维）和 40 类 logits；取这张图 sketch 的 CLIP ViT-B/32 向量 `v`（未归一化，Stage 1 的回归目标）；
3. 画 `z` 对 `v`：按 `v` 排序的两条色带、逐维散点、以及“自己的 sketch”在全部测试图片里的余弦相似度名次。

> 这一格没有在生成 notebook 的环境里运行过（那里没有数据集、检查点和 PyTorch）。画图函数用随机数组单独测试过；读数据的部分直接调用仓库里 `b2l.t2t` 的函数。
""")
code(r"""
def plot_eeg_trial(eeg, title):
    # eeg: (128, 440) array
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
    lim = np.percentile(np.abs(eeg), 99)
    im = axes[0].imshow(eeg, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    axes[0].set_xlabel("Time sample (1 kHz, samples 20-459)"); axes[0].set_ylabel("Channel (128)"); axes[0].set_title(title, loc="left", fontsize=11)
    fig.colorbar(im, ax=axes[0], fraction=0.03, pad=0.02, label="Amplitude (standardized)")
    for k, ch in enumerate([0, 31, 63, 95, 127]):
        axes[1].plot(eeg[ch] / (lim + 1e-9) + 2.2 * k, lw=0.8, color="#1F5A8A")
    axes[1].set_yticks([2.2 * k for k in range(5)], [f"ch {c}" for c in [0, 31, 63, 95, 127]]); axes[1].set_xlabel("Time sample")
    axes[1].set_title("Five example channels", loc="left", fontsize=11); axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); return fig

def plot_z_vs_v(z, v, cos_all=None, own_index=None, title=""):
    # z, v: (512,) arrays. cos_all: cosine of z to every candidate sketch feature; own_index: position of the true picture in cos_all
    cos = float(z @ v / (np.linalg.norm(z) * np.linalg.norm(v)))
    n = 3 if cos_all is not None else 2
    fig = plt.figure(figsize=(4.6 * n, 3.6)); gs = fig.add_gridspec(2, n, height_ratios=[1, 1])
    order = np.argsort(v); lim = np.percentile(np.abs(np.concatenate([z, v])), 99)
    for row, (vec, name, col) in enumerate([(v, "v: CLIP feature of the sketch (target)", "#1E7A5A"), (z, "z: EEG vector from ChannelNet", "#1F5A8A")]):
        ax = fig.add_subplot(gs[row, 0]); ax.imshow(vec[order][None, :], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_yticks([]); ax.set_title(name, loc="left", fontsize=10, color=col)
        ax.set_xlabel("512 dimensions, sorted by v" if row else ""); ax.set_xticks([] if row == 0 else [0, 255, 511])
    ax = fig.add_subplot(gs[:, 1]); ax.scatter(v, z, s=6, alpha=0.5, color="#1F5A8A")
    lo, hi = min(v.min(), z.min()), max(v.max(), z.max()); ax.plot([lo, hi], [lo, hi], color="#4A5A66", lw=1, ls="--")
    ax.set_xlabel("v (sketch feature), per dimension"); ax.set_ylabel("z (EEG vector)"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"cos(z, v) = {cos:.2f}   |z| = {np.linalg.norm(z):.1f}   |v| = {np.linalg.norm(v):.1f}", loc="left", fontsize=10)
    if cos_all is not None:
        ax = fig.add_subplot(gs[:, 2]); ax.hist(np.delete(cos_all, own_index), bins=40, color="#8A97A1")
        ax.axvline(cos_all[own_index], color="#C2540A", lw=2)
        rank = int((cos_all > cos_all[own_index]).sum()) + 1
        ax.set_title(f"Own sketch ranks {rank} of {len(cos_all)} by cosine", loc="left", fontsize=10)
        ax.set_xlabel("cos(z, sketch feature of each test picture)"); ax.set_ylabel("Pictures"); ax.spines[["top", "right"]].set_visible(False)
    if title: fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); return fig, cos

def plot_top5(probs, id2label, true_id, title=""):
    top = np.argsort(probs)[::-1][:5]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ax.barh([id2label[int(i)] for i in top][::-1], probs[top][::-1] * 100, color=["#C2540A" if int(i) == int(true_id) else "#8A97A1" for i in top][::-1])
    for y, p in enumerate(probs[top][::-1] * 100): ax.text(p + 1, y, f"{p:.1f}%", va="center")
    ax.set_xlim(0, 110); ax.set_xlabel("Predicted probability (%), 40 classes; orange = true class"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11); fig.tight_layout(); return fig
""")
code(r"""
# [HPC] 公共准备：载入数据集、sketch 的 CLIP 特征缓存、编码器的读取函数
if not HAVE_DATA:
    print("SKIPPED [HPC]. Missing dataset:", DATA)
else:
    import torch
    # 用 REF 提交里的 b2l.t2t 代码，不受当前检出分支影响
    _src = Path(tempfile.mkdtemp()); subprocess.run(f"git -C {REPO} archive {REF} src | tar -x -C {_src}", shell=True, check=True)
    sys.path.insert(0, str(_src / "src"))
    from b2l.t2t.dataset import load_raw_cvpr2017, load_split_indices, slice_eeg, resolve_image_path, extract_or_load_clip_embeddings
    from b2l.t2t.channelnet import ChannelNetEncoder

    import b2l.t2t.dataset as _ds, pickle, struct

    # 这个 EEG 文件是旧版 torch.save 格式（一个 pickle 后面顺序跟着各个 storage 的原始数据），整个读入要 3 GB 以上内存。
    # 下面的读取器只解析 pickle 里的结构，记下每条 EEG 在文件里的位置，用到哪条才读哪条，2 GB 内存的 CPU 会话也能跑。
    _DT = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "LongStorage": "<i8", "IntStorage": "<i4", "ShortStorage": "<i2",
           "CharStorage": "i1", "ByteStorage": "u1", "BoolStorage": "?", "HalfStorage": "<f2"}
    class _LazyStorage:
        def __init__(self, dtype, numel): self.dtype, self.numel, self.file_offset, self.path = dtype, int(numel), None, None
    class LazyTensor:
        # 只实现后面用到的三个方法：size / numpy / float
        def __init__(self, storage, offset, size): self.storage, self.offset, self.shape = storage, int(offset), tuple(int(x) for x in size)
        def size(self, d=None): return self.shape if d is None else self.shape[d]
        def numpy(self):
            st = self.storage; n = int(np.prod(self.shape)); item = np.dtype(st.dtype).itemsize
            with open(st.path, "rb") as f:
                f.seek(st.file_offset + self.offset * item); buf = f.read(n * item)
            return np.frombuffer(buf, dtype=st.dtype).reshape(self.shape).copy()
        def float(self): return torch.from_numpy(self.numpy().astype(np.float32))
        def item(self): return self.numpy().reshape(-1)[0].item()
        def __int__(self): return int(self.item())
    class _LegacyUnpickler(pickle.Unpickler):
        def __init__(self, f): super().__init__(f, encoding="utf-8"); self.storages = {}
        def find_class(self, mod, name):
            if mod == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                def rebuild(storage, offset, size, stride, *rest):
                    size = tuple(int(x) for x in size)
                    contiguous = tuple(int(np.prod(size[i + 1:])) for i in range(len(size)))
                    assert tuple(int(x) for x in stride) == contiguous, ("non-contiguous tensor", size, stride)
                    return LazyTensor(storage, offset, size)
                return rebuild
            if mod == "torch" and name.endswith("Storage"): return name
            return super().find_class(mod, name)
        def persistent_load(self, pid):
            kind, storage_type, root_key, location, numel, view = pid
            assert kind == "storage" and view is None, pid
            if root_key not in self.storages: self.storages[root_key] = _LazyStorage(_DT[storage_type], numel)
            return self.storages[root_key]
    def load_legacy_lazy(path):
        path = str(path)
        with open(path, "rb") as f:
            magic = pickle.load(f); assert magic == 0x1950A86A20F9469CFC6C, hex(magic)
            pickle.load(f); pickle.load(f)                      # protocol version, system info
            up = _LegacyUnpickler(f); obj = up.load()
            for key in pickle.load(f):                          # storages follow in this order: int64 count, then raw data
                st = up.storages[key]; numel = struct.unpack("<q", f.read(8))[0]
                assert numel == st.numel, (key, numel, st.numel)
                st.file_offset, st.path = f.tell(), path
                f.seek(numel * np.dtype(st.dtype).itemsize, 1)
            assert f.tell() == os.path.getsize(path), ("storage walk does not end at the end of the file", f.tell(), os.path.getsize(path))
        return obj
    def load_raw_lowmem(path):
        # 与 load_raw_cvpr2017(subject=0) 得到同样的结构
        with open(path, "rb") as f: legacy = f.read(2) != b"PK"
        try:
            loaded = load_legacy_lazy(path) if legacy else torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            how = "lazy reader for the legacy format" if legacy else "mmap"
        except Exception as e:
            mem_gb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
            print("low-memory load failed:", type(e).__name__, e, f"| RAM {mem_gb:.0f} GB")
            if mem_gb < 8: raise
            loaded = torch.load(path, map_location="cpu", weights_only=False); how = "full load"
        recs = list(loaded["dataset"]); images = list(loaded["images"])
        return _ds.RawCVPR2017(records=recs, labels=list(loaded["labels"]), images=images, id2label=_ds.build_id2label(recs, images),
                               subject=0, all_image_ids=[int(r["image"]) for r in recs]), how
    raw, _how = load_raw_lowmem(DATA / "block/eeg_55_95_std.pth"); print("EEG file loaded via", _how, "| torch", torch.__version__)
    _r0 = raw.records[0]; print("record 0:", {k: (tuple(v.size()) if hasattr(v, "size") else v) for k, v in _r0.items()})
    test_idx, _ = load_split_indices(raw, DATA / "block/block_splits_by_image_all.pth", "test")
    V = extract_or_load_clip_embeddings(raw.images, DATA / "images", cache_path=B2L_ROOT / "data/processed/thought2text/clip_vitb32_sketch.pt").numpy()
    print(len(raw.records), "records |", len(test_idx), "test trials | sketch features", V.shape)

    def load_encoder(path):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        enc = ChannelNetEncoder.from_config(blob["model_config"]); enc.load_state_dict(blob["model"]); enc.eval()
        return enc, {int(k): str(v) for k, v in blob["id2label"].items()}

    def find_record(image_name, subject):
        img = raw.images.index(image_name)
        hits = [i for i, r in enumerate(raw.records) if int(r["image"]) == img and int(r["subject"]) == int(subject)]
        assert len(hits) == 1, (image_name, subject, hits); return hits[0], img

    def encode(enc, rec_idx):
        x = slice_eeg(raw.records[rec_idx]["eeg"]).unsqueeze(0)            # (1, 1, 128, 440)
        with torch.no_grad(): z, logits = enc(x)
        return x[0, 0].numpy(), z[0].numpy(), torch.softmax(logits[0], -1).numpy()
""")
code(r"""
S1_AUTHOR = B2L_ROOT / "checkpoints/t2t/stage1/channelnet_author_seed42/best.pt"
HAVE_TRACE = HAVE_DATA and S1_AUTHOR.exists()
if not HAVE_TRACE:
    print("SKIPPED [HPC]. Missing:", "" if HAVE_DATA else str(DATA), "" if S1_AUTHOR.exists() else str(S1_AUTHOR))
else:
    enc, id2label = load_encoder(S1_AUTHOR)
    rec_idx, img_idx = find_record(meta["image_id"], meta["subject_id"])
    assert rec_idx in set(test_idx), "the traced trial should be a test trial"
    print("record_idx", rec_idx, "| position in test split", test_idx.index(rec_idx), "(walkthrough sample_id =", SAMPLE_ID, ")")
    eeg, z, probs = encode(enc, rec_idx); v = V[img_idx]
    pred_id = int(probs.argmax()); true_id = int(raw.records[rec_idx]["label"])
    print("true:", id2label[true_id], "| predicted:", id2label[pred_id], f"({probs[pred_id]*100:.1f}%)")
    print("same label as the one recorded for generation:", id2label[pred_id] == meta["pred_label"])

    test_pics = sorted({int(raw.records[i]["image"]) for i in test_idx})
    Vt = V[test_pics]; cos_all = (Vt @ z) / (np.linalg.norm(Vt, axis=1) * np.linalg.norm(z))
    tag = f"test trial {SAMPLE_ID}: subject {meta['subject_id']}, {meta['image_id']} ({meta['true_label']})"
    f1 = plot_eeg_trial(eeg, "EEG input, " + tag); f1.savefig(OUT / "fig_trace_eeg.png", dpi=200); plt.show()
    f2, cos = plot_z_vs_v(z, v, cos_all, test_pics.index(img_idx), "Stage 1 output vs. its regression target, " + tag); f2.savefig(OUT / "fig_trace_z_vs_v.png", dpi=200); plt.show()
    f3 = plot_top5(probs, id2label, true_id, "Stage 1 class prediction"); f3.savefig(OUT / "fig_trace_top5.png", dpi=200); plt.show()

    rank = int((cos_all > cos_all[test_pics.index(img_idx)]).sum()) + 1
    np.savez(OUT / f"sample{SAMPLE_ID}_arrays.npz", eeg=eeg, z=z, v=v, probs=probs, cos_all=cos_all)
    stats = {"record_idx": rec_idx, "cos_z_v": cos, "z_norm": float(np.linalg.norm(z)), "v_norm": float(np.linalg.norm(v)),
             "pred_matches_recorded_label": bool(id2label[pred_id] == meta["pred_label"]), "true_label": id2label[true_id], "own_sketch_rank": rank, "n_test_pictures": len(test_pics), "pred_label": id2label[pred_id], "pred_prob": float(probs[pred_id]),
             "top5": [[id2label[int(i)], float(probs[i])] for i in np.argsort(probs)[::-1][:5]]}
    json.dump(stats, open(OUT / f"sample{SAMPLE_ID}_stage1_stats.json", "w"), indent=2); print(json.dumps(stats, indent=2))
    (OUT / "images").mkdir(exist_ok=True)
    for variant in ("rgb", "sketch"):
        p = resolve_image_path(DATA / "images", meta["image_id"], variant); shutil.copy(p, OUT / "images" / p.name)
    for n in ["fig_trace_eeg.png", "fig_trace_z_vs_v.png", "fig_trace_top5.png", f"sample{SAMPLE_ID}_arrays.npz", f"sample{SAMPLE_ID}_stage1_stats.json"]:
        record(n, "Stage 1 trace of the test trial (HPC)")
""")

# ------------------------------------------------------------------ Part 2
md(r"""
## 2. Two different images in one category（A–E 五组，验证集）

### 2.1 [REPO] 把五组的逐试次结果拼成一张表，并复算 Table II 的同类二选一

每组的 `controls_val_pairs2023_full_stage3.jsonl` 给出 1,994 条验证试次的：真实类别、该组编码器的预测标签 `native_label`、自由生成的描述 `standard`、目标照片与同类干扰照片的路径。
`val_scoring/stage3/system_k.csv`（k = 0…4 对应 A…E）给出 CLIP ViT-L/14 对每条试次的判定（目标得分更高 = 1，平局 = 0.5，否则 0）。
""")
code(r"""
G = list("ABCDE"); KD = "results/t2t_kd/seed42"
val = None
for k, g in enumerate(G):
    rows = pd.DataFrame(git_jsonl(f"{KD}/{g}/controls/controls_val_pairs2023_full_stage3.jsonl"))
    sc = git_csv(f"{KD}/val_scoring/stage3/system_{k}.csv")[["record_idx", "native_label", "standard", "standard_score"]]
    m = rows.merge(sc, on="record_idx", suffixes=("", "_sc"))
    assert (m.native_label == m.native_label_sc).all() and (m.standard == m.standard_sc).all(), g   # 确认 system_k 就是第 k 组
    if val is None:
        val = m[["record_idx", "subject", "image_id", "image_path", "label_string", "caption", "foil_path"]].rename(columns={"caption": "reference"})
        val["picture"] = val.image_path.str.extract(r"/([^/]+)\.JPEG$"); val["foil"] = val.foil_path.str.extract(r"/([^/]+)\.JPEG$")
        val = val.drop(columns=["image_path", "foil_path"])
    m = m.set_index("record_idx").loc[val.record_idx]
    val[f"pred_{g}"] = m.native_label.values; val[f"cap_{g}"] = m.standard.values; val[f"win_{g}"] = m.standard_score.values
val["all5_correct"] = np.logical_and.reduce([val[f"pred_{g}"] == val.label_string for g in G])
print(len(val), "validation trials,", val.picture.nunique(), "pictures,", val.label_string.nunique(), "classes")

chk = pd.DataFrame({"group": G,
    "val_class_acc_%": [round(100 * (val[f"pred_{g}"] == val.label_string).mean(), 2) for g in G],
    "forced_choice_%_by_picture": [round(100 * val.groupby("picture")[f"win_{g}"].mean().mean(), 1) for g in G]})
display(chk)   # 期望 forced choice：50.5 / 49.0 / 51.1 / 48.1 / 50.4（Table II）
print("trials that all five groups classify correctly:", int(val.all5_correct.sum()), "of", len(val))
val.to_csv(OUT / "val_trials_A_to_E.csv", index=False); record("val_trials_A_to_E.csv", "1,994 validation trials x A-E: predicted label, caption, forced-choice outcome (repo)")
""")

md(r"""
### 2.2 [REPO] 挑选规则

要一对“典型”的例子，规则写死在代码里，避免手挑：

1. 同一类别的两张不同照片，且**同一位被试**看这两张照片的试次都被 **A–E 五组全部分类正确**；
2. 第二张照片正好是实验里给第一张配的同类干扰照片（`foil`），这样例子就是二选一测试实际比较的那一对；
3. 类别取 `coffee mug`，和汇报开头的杯子问题对应。
""")
code(r"""
ok = val[val.all5_correct]
cands = []
for (label, subj), d in ok.groupby(["label_string", "subject"]):
    have = dict(zip(d.picture, d.record_idx))
    for _, r in d.iterrows():
        if r.foil in have:
            cands.append({"class": label, "subject": subj, "picture_1": r.picture, "record_1": r.record_idx, "picture_2": r.foil, "record_2": have[r.foil]})
cands = pd.DataFrame(cands)
print(len(cands), "candidate pairs over", cands["class"].nunique(), "classes")
mug = cands[cands["class"] == "coffee mug"].reset_index(drop=True); display(mug)

def pair_table(r1, r2):
    a, b = val.set_index("record_idx").loc[[r1, r2]].to_dict("records")
    rows = [{"group": g, "pred_1": a[f"pred_{g}"], "caption_1": a[f"cap_{g}"], "pred_2": b[f"pred_{g}"], "caption_2": b[f"cap_{g}"]} for g in G]
    return a, b, pd.DataFrame(rows)
for _, c in mug.iterrows():
    a, b, t = pair_table(c.record_1, c.record_2)
    print(f"\nsubject {c.subject} | {c.picture_1}: {a['reference']}  ||  {c.picture_2}: {b['reference']}")
    for _, r in t.iterrows(): print(f"  {r.group}: {r.caption_1}  ||  {r.caption_2}")
""")
md(r"""
汇报用 **被试 4：`n03063599_4204`（两只橙色杯子）与 `n03063599_550`（苹果图案的彩色陶瓷杯）**。两张照片的参考描述在颜色和图案上差别很大，五组对两条试次都预测 `coffee mug`，而十句生成描述都以 “A white coffee mug …” 开头，没有一句提到橙色或苹果图案。

下面把这一对固定下来并导出。表里也给出这两条试次的二选一判定；单条试次的判定噪声很大，只有 333 张图片的平均值才有解释意义。
""")
code(r"""
PAIR = {"subject": 4, "picture_1": "n03063599_4204", "picture_2": "n03063599_550"}
sel = mug[(mug.subject == PAIR["subject"]) & (mug.picture_1 == PAIR["picture_1"]) & (mug.picture_2 == PAIR["picture_2"])]
assert len(sel) == 1, "the fixed pair must satisfy the selection rule"
c = sel.iloc[0]; a, b, pair = pair_table(c.record_1, c.record_2)
pair["win_1"] = [a[f"win_{g}"] for g in G]; pair["win_2"] = [b[f"win_{g}"] for g in G]
display(pair)
info = {"class": "coffee mug", "subject": int(c.subject),
        "picture_1": {"image": c.picture_1, "record_idx": int(c.record_1), "reference": a["reference"], "foil_in_experiment": a["foil"]},
        "picture_2": {"image": c.picture_2, "record_idx": int(c.record_2), "reference": b["reference"], "foil_in_experiment": b["foil"]},
        "captions": pair.to_dict("records")}
json.dump(info, open(OUT / "pair_coffee_mug.json", "w"), indent=2, ensure_ascii=False); pair.to_csv(OUT / "pair_coffee_mug_captions.csv", index=False)
record("pair_coffee_mug.json", "selected same-class pair with A-E captions (repo)")
words = ["orange", "apple", "leaf", "colorful", "two"]
caps = " ".join(list(pair.caption_1) + list(pair.caption_2)).lower()
print({w: (w in caps) for w in words}, "| captions starting with 'A white coffee mug':", sum(s.startswith("A white coffee mug") for s in list(pair.caption_1) + list(pair.caption_2)), "of 10")
""")

md(r"""
### 2.3 [REPO] 这两条试次的 `z` 离各自的 sketch 特征有多近

`results/t2t_instance_contrastive/seed42/diagnosis_baseline_groups/per_trial_{A..E}.csv` 记录了每条验证试次的 `cos(z, v)`、`z` 与 `v` 的模长，以及“自己的 sketch”在同类图片里的名次（`class_rank` / `class_n`）和在全部 333 张验证图片里的名次（`global_rank`）。
""")
code(r"""
diag = []
for g in G:
    d = git_csv(f"results/t2t_instance_contrastive/seed42/diagnosis_baseline_groups/per_trial_{g}.csv")
    d = d[d.record_idx.isin([c.record_1, c.record_2])][["record_idx", "target_cos", "z_norm", "v_norm", "class_rank", "class_n", "global_rank"]]
    d.insert(0, "group", g); diag.append(d)
diag = pd.concat(diag).astype({"record_idx": int, "class_rank": int, "class_n": int, "global_rank": int})
diag["picture"] = diag.record_idx.map({int(c.record_1): c.picture_1, int(c.record_2): c.picture_2})
display(diag.sort_values(["picture", "group"]).reset_index(drop=True))
diag.to_csv(OUT / "pair_coffee_mug_z_vs_v.csv", index=False); record("pair_coffee_mug_z_vs_v.csv", "cos(z, v) and sketch ranks for the two trials, A-E (repo)")

dA = git_csv("results/t2t_instance_contrastive/seed42/diagnosis_baseline_groups/per_trial_A.csv")
fig, ax = plt.subplots(figsize=(6.4, 2.8)); ax.hist(dA.target_cos, bins=50, color="#8A97A1")
for rec, col in [(c.record_1, "#C2540A"), (c.record_2, "#1F5A8A")]:
    ax.axvline(float(dA[dA.record_idx == rec].target_cos.iloc[0]), color=col, lw=2)
ax.set_xlabel("cos(z, v) per validation trial, group A (orange/blue = the two mug trials)"); ax.set_ylabel("Trials"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig_valA_cos_z_v.png", dpi=200); plt.show(); record("fig_valA_cos_z_v.png", "distribution of cos(z, v), group A validation (repo)")
""")

md(r"""
### 2.4 [HPC] 两张真实照片（和 sketch），以及 `z` 能否分开这两只杯子

复制两张照片与 sketch；如果 A–E 的 Stage 1 检查点在，再算每组的 `cos(z_i, v_j)` 2×2 表：对角线大于非对角线，才说明 `z` 更靠近自己那张图。
""")
code(r"""
KD_S1 = {"A": "kd_A_s42_f5a0b6168e09dbb5", "B": "kd_B_s42_d3d5ca1007b1db23", "C": "kd_C_s42_cc55008c80028398", "D": "kd_D_s42_2380410c64ae3edd", "E": "kd_E_s42_afa3534d9887c2c3"}
if not HAVE_DATA:
    print("SKIPPED [HPC]. Missing dataset:", DATA)
    print("Photos needed for the slide:", f"{DATA}/images/n03063599/{PAIR['picture_1']}.JPEG", f"{DATA}/images/n03063599/{PAIR['picture_2']}.JPEG", sep="\n  ")
else:
    (OUT / "images").mkdir(exist_ok=True)
    for name in (PAIR["picture_1"], PAIR["picture_2"]):
        for variant in ("rgb", "sketch"):
            p = resolve_image_path(DATA / "images", name, variant); shutil.copy(p, OUT / "images" / p.name)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    from PIL import Image
    for ax, (name, variant) in zip(axes, [(PAIR["picture_1"], "rgb"), (PAIR["picture_1"], "sketch"), (PAIR["picture_2"], "rgb"), (PAIR["picture_2"], "sketch")]):
        ax.imshow(Image.open(resolve_image_path(DATA / "images", name, variant)).convert("RGB")); ax.set_title(f"{name} ({variant})", fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "fig_pair_photos.png", dpi=200); plt.show(); record("images/", "photos and sketches of the selected pictures (HPC)")

    rows = []
    for g, run in KD_S1.items():
        ck = B2L_ROOT / "checkpoints/t2t/stage1" / run / "best.pt"
        if not ck.exists(): print("missing", ck); continue
        enc_g, _ = load_encoder(ck)
        for r, n in ((c.record_1, PAIR["picture_1"]), (c.record_2, PAIR["picture_2"])):   # record_idx 与图片、被试对得上
            assert raw.images[int(raw.records[int(r)]["image"])] == n and int(raw.records[int(r)]["subject"]) == PAIR["subject"]
        zs = [encode(enc_g, int(r))[1] for r in (c.record_1, c.record_2)]
        vs = [V[raw.images.index(n)] for n in (PAIR["picture_1"], PAIR["picture_2"])]
        cs = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
        rows.append({"group": g, "cos(z1,v1)": cs(zs[0], vs[0]), "cos(z1,v2)": cs(zs[0], vs[1]), "cos(z2,v1)": cs(zs[1], vs[0]), "cos(z2,v2)": cs(zs[1], vs[1])})
    if rows:
        zz = pd.DataFrame(rows).round(3); display(zz); zz.to_csv(OUT / "pair_coffee_mug_cos_2x2.csv", index=False); record("pair_coffee_mug_cos_2x2.csv", "2x2 cosine table per group (HPC)")
""")

md("## 3. 打包")
code(r"""
json.dump(MANIFEST, open(OUT / "MANIFEST.json", "w"), indent=2, ensure_ascii=False)
zpath = OUT.parent / "talk_materials.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob("*")):
        if p.is_file(): zf.write(p, p.relative_to(OUT.parent))
print("wrote", zpath, f"({zpath.stat().st_size/1e6:.2f} MB)")
for k, v in MANIFEST["files"].items(): print(f"  {k:<36} {v}")
if not HAVE_DATA: print("\nStill missing (run this notebook on HPC): EEG / z / v figures of the traced trial, and the photos of both examples.")
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "t2t_talk_materials.ipynb")
print("cells:", len(C))
