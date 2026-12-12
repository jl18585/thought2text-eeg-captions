# 阶段③–⑧保存了什么：文件与指标字典

每次训练在 `$B2L_ROOT/results/stage4/<subject>/<运行名>/` 下写这些文件。除 `val_predictions.npz` 和 checkpoint 外，
其余都由 `scripts/run_on_node.sh collect` 复制进仓库的 `results/`。

| 文件 | 粒度 | 进 git | 用途 |
|---|---|---|---|
| `config.yaml` | 每次运行 | ✅ | 这次运行实际使用的完整配置 |
| `summary.json` | 每次运行 | ✅ | 最好的 epoch、停止原因、基线、GPU、划分哈希、代码 commit |
| `metrics.csv` | 每个 epoch | ✅ | 训练曲线、泛化差距、检索曲线 |
| `steps.csv` | 每个 step | ✅ | 学习率日程、逐步损失、梯度范数 |
| `val_ranks.csv` | 每个验证样本（最好的 epoch） | ✅ | 哪些图片/概念容易、哪些难；检索错成了什么 |
| `train.log` | 文本 | ✅ | 排查问题 |
| `val_predictions.npz` | 最好的 epoch | ❌ 留在服务器 | EEG 向量、相似度矩阵：t-SNE/UMAP、热力图、混淆分析 |
| `checkpoints/.../best.pt` | 最好的 epoch | ❌ 留在服务器 | 模型权重：可视化时间卷积核、空间卷积（电极）权重；阶段⑤⑥加载 |
| `checkpoints/.../last.pt` | 最后一个 epoch | ❌ 留在服务器 | 含优化器和学习率日程状态 |

同一组运行（同一个 `experiment.tag`）另有 `selected_<tag>.json`（每条路线选中的运行）和 `sweep_<tag>.md`（对比表）。

## `metrics.csv` 的列

前缀 `val_` = 验证集 740 个条件；前缀 `trsub_` = 固定抽取的 740 个训练样本，用 eval 模式（关闭 dropout）评估。
两者算法完全相同，所以 `trsub_*` 与 `val_*` 的差就是泛化差距。

| 列 | 含义 |
|---|---|
| `epoch` | 第几个 epoch（从 1 开始） |
| `lr` | 这个 epoch 最后一步的学习率 |
| `train_loss` | 训练时的平均损失（训练模式，带 dropout；路线 A 是对比损失，路线 B 是 MSE） |
| `grad_norm` | 这个 epoch 各步梯度范数的平均值（只测量，不裁剪） |
| `*_contrastive` | 对称对比损失，按 128 一批计算后平均。**两条路线都记**，可以跨路线比较 |
| `*_mse` | 配对向量的 MSE。两条路线都记 |
| `*_cos` | EEG 向量与对应图片向量的平均余弦相似度 |
| `*_top1` `*_top3` `*_top5` `*_top10` | N 选 1 检索：正确图片排进前 k 的比例 |
| `*_mrr` | 平均倒数排名（1 = 全部排第一）。用到所有样本的排名，比 Top-k 抖动小 |
| `*_median_rank` `*_mean_rank` | 正确图片排名的中位数 / 平均数（1 最好，随机约为 370） |
| `*_emb_mean_norm` | 所有 EEG 向量的平均向量的长度。接近 1 说明预测几乎都一样（塌缩），接近 0 说明分散 |
| `*_pair_cos` | 不同 EEG 向量两两之间的平均余弦。和 `summary.json` 里的 `target_pair_cos_val` 对比，可以看预测是否比真实图片向量更“挤” |
| `val_loss` | 这条路线自己的验证损失（A = `val_contrastive`，B = `val_mse`） |
| `elapsed_s` | 从训练开始算的秒数 |
| `improved` | 这个 epoch 是否刷新了监控指标的最好值（1 = 刷新并保存了 `best.pt`） |

## `summary.json` 里与解释有关的字段

| 字段 | 含义 |
|---|---|
| `select_by` / `best_value` / `best_epoch` | 监控指标、它的最好值、对应的 epoch |
| `stop_reason` / `epochs_run` | `early_stop` 或 `max_epochs`；实际训练了多少个 epoch |
| `baselines.mean_predictor_val_cos` / `_mse` | “不看 EEG，永远输出训练图片的平均向量”能得到的余弦和 MSE。模型的 `val_cos` 要明显高于它才说明学到了与具体图片有关的信息 |
| `baselines.target_pair_cos_val` | 验证集真实图片向量两两之间的平均余弦 |
| `baselines.chance_val_top1` / `_mrr` / `_median_rank` | 随机水平 |
| `best_reload_matches_log` | 重新加载 `best.pt` 后算出的指标与日志一致 |
| `split` / `git` | 数据划分哈希、代码 commit |

## `val_predictions.npz`（服务器上）

```python
d = np.load("val_predictions.npz")
d["z_eeg"]     # 740 × 768，最好 epoch 的 EEG 向量（已单位归一化）
d["sim"]       # 740 × 740，sim[i, j] = EEG i 与图片 j 的余弦相似度（float16）
d["rank"]      # 740，正确图片的排名（1 最好）
d["topk"]      # 740 × 10，相似度最高的 10 张图片在验证集里的位置
d["cond_idx"]  # 740，每个位置对应 manifest_train.csv 的 cond_idx
```

图片端的向量在 `$B2L_ROOT/data/features/clip_vitl14_train.npy`，按 `cond_idx` 取行即可。

## 阶段⑤：`results/stage5/<subject>/<tag>/`

| 文件 | 粒度 | 进 git | 内容 |
|---|---|---|---|
| `comparison.md` / `comparison.json` | 每个 tag | ✅ | 各路线的测试指标、对照、路线之间的配对比较 |
| `<运行名>/test_summary.json` | 每个模型 | ✅ | 指标、置信区间、随机水平、三种对照、checkpoint 的 SHA-256 和 epoch、选中时的验证集指标 |
| `<运行名>/test_ranks.csv` | 每个测试条件 | ✅ | 正确图片的排名和得分、前 5 个候选及得分、是否进前 k |
| `<运行名>/test_similarity.csv` | 200 × 200 | ✅ | 得分矩阵，行 = EEG 条件，列 = 候选图片，行列都按概念名标注 |
| `<运行名>/test_errors.md` | 每个模型 | ✅ | 排第 1 的条件、最有把握的错误、差一点的错误 |
| `<运行名>/test_predictions.npz` | 每个模型 | ❌ 留在服务器 | 200 × 768 的 EEG 向量、得分矩阵 |
| `eval.log` | 文本 | ✅ | 评估日志 |
| `../test_evaluations.jsonl` | 每次评估一行 | ✅ | 测试集被评估过几次、每次用的 checkpoint 和结果 |

`test_summary.json` 的主要字段：

| 字段 | 含义 |
|---|---|
| `metrics.top1/3/5/10`、`mrr`、`median_rank`、`mean_rank` | 200 选 1 检索 |
| `metrics.test_cos` / `test_mse` / `test_contrastive` | EEG 向量与正确图片向量的余弦、MSE、对比损失 |
| `metrics.emb_mean_norm` / `pair_cos` | 测试 EEG 向量是否塌缩（含义同阶段④） |
| `metrics.mean_margin` | 正确图片得分减去最高的错误图片得分，平均值。负数说明通常有错误图片得分更高 |
| `metrics.clip_sim_pred1_true_when_wrong` | 第 1 名选错时，它与正确图片的图像相似度；对照 `baselines.mean_image_image_cos`（随便挑一张的平均相似度） |
| `ci95.*` | 95% bootstrap 置信区间 |
| `chance.*` | 随机水平 |
| `controls.shuffled_pairing.<指标>` | 打乱配对后的平均值、95 分位、最大值、p 值 |
| `controls.cyclic_shift.top1.curve` | 长度 200 的数组，第 s 个是配对错开 s 行时的 Top-1（s = 0 是真实配对） |
| `controls.untrained_model` | 未训练网络的指标 |
| `validation_at_selection` | 这个 checkpoint 被选中时的验证集指标，用来对照验证集与测试集的差距 |

`test_ranks.csv` 的列：`cond_idx`、`concept`、`img_relpath`、`rank`、`sim_true`、`margin`、`clip_sim_pred1_true`、
`correct_top1/3/5/10`、`pred1_concept … pred5_concept`、`pred1_sim … pred5_sim`。
两个模型的 `test_ranks.csv` 行顺序相同，可以直接按行配对比较。

## 阶段③第 2 部分：参考描述 `metadata/captions/`

| 文件 | 内容 |
|---|---|
| `qwen25vl7b_train.csv` / `qwen25vl7b_test.csv` | 每张图片一行：`cond_idx`、`img_relpath`、`concept`、`caption`、`source`（`vlm` 或 `template`）、`mentions_concept`（描述里是否出现物体名） |
| `qwen25vl7b_meta.json` | 用的模型、提示词、解码方式、每个部分的统计（条数、平均词数、不重复条数、出现物体名的比例、带 “photo/image” 字样的条数、退回模板的条数） |
| `qwen25vl7b_simple_train.csv` / `_test.csv` / `_meta.json` | 第二套简短描述（平均 7 个词，只写主要物体和它们的关系），列和行顺序与第一套相同；`_meta.json` 多了再问一次的规则和统计（`n_asked_twice`、`n_second_try_kept`、`n_still_over_limit`） |

行顺序与阶段①的对应表一致（`cond_idx` 就是 EEG 条件编号）；阶段⑥读入时会逐行核对 `img_relpath`。
服务器上另有 `*_raw.jsonl`（模型的原始输出，也是断点续跑用的文件）。

## 阶段⑥：`results/stage6/<subject>/<tag>/`

每条路线一个目录 `<运行名>/`（运行名与阶段④相同），外加这一组的 `adapters.json`、`comparison.md`、`stage6.log`。

| 文件 | 粒度 | 进 git | 用途 |
|---|---|---|---|
| `config.yaml` | 每次运行 | ✅ | 实际使用的完整配置 |
| `prompt.json` | 每次运行 | ✅ | 渲染后的提示词原文、EEG 位置前后的 token、结束符 |
| `summary.json` | 每次运行 | ✅ | 最好的一次评估、停止原因、对照、生成统计、冻结检查、来源（EEG checkpoint 与描述文件的 SHA-256） |
| `metrics.csv` | 每次评估（第 0 行是训练前） | ✅ | 验证损失曲线、三个对照、训练子集损失、soft prompt 统计 |
| `steps.csv` | 每个 step | ✅ | 学习率、损失、token 准确率、梯度范数、soft prompt 长度 |
| `samples.jsonl` | 每次评估 × 16 个固定验证样本 | ✅ | 生成的描述怎样随训练变化 |
| `val_captions.csv` | 每个验证样本（最好的 Adapter） | ✅ | 参考描述、生成的描述（真实 EEG / 打乱 EEG）、逐样本损失、是否说出物体、词重合度 |
| `train.log` | 文本 | ✅ | 排查问题 |
| `checkpoints/stage6/.../adapter_best.pt` | 最好的一次评估 | ❌ 留在服务器 | Adapter 权重（约 11 MB）+ 提示词 + 来源；阶段⑦加载 |
| `checkpoints/stage6/.../adapter_last.pt` | 最后一次评估 | ❌ 留在服务器 | 另含优化器和学习率日程状态 |

`adapters.json`：每条路线选中的 Adapter 路径和 SHA-256、所用 LLM、提示词、描述文件，阶段⑦直接读它。
带图片阶段的 tag 另有 `image_adapter` 一项（图片 Adapter），各路线 `summary.json` 里多出 `source`（`eeg` 或 `image`）、
`init_from`（从哪个 Adapter 开始）和 `before_training_with_init`（图片 Adapter 直接读这条路线 EEG 向量时的验证损失和生成统计）。
`paired_stats.md` / `paired_stats.json`：对验证条件做 bootstrap 得到的置信区间和两条路线的配对比较，由
`python scripts/stage6_stats.py results/stage6/<subject>/<tag>` 从 `val_captions.csv` 算出，不需要 GPU，在本地的仓库副本上就能跑。
`python scripts/stage6_report.py` 按当前的计分规则重算 `object_hit`、`f1` 并重写 `comparison.md`（在服务器上跑，只用 CPU）。

### `metrics.csv` 的列

损失都是“每个描述 token 的平均交叉熵”（自然对数），越小越好。

| 列 | 含义 |
|---|---|
| `eval`、`step`、`epoch`、`lr`、`time_s` | 第几次评估、已训练步数、折合轮数、当时的学习率、已用秒数 |
| `train_loss` | 上次评估以来各步训练损失的平均 |
| `val_loss`、`val_ppl`、`val_tok_acc` | 验证集（真实 EEG）：损失、困惑度 exp(loss)、“最可能的下一个 token 就是参考 token”的比例 |
| `val_loss_shuffled`、`val_tok_acc_shuffled` | 对照：每个样本换成物体不同的另一个样本的 EEG 向量 |
| `val_loss_meanvec` | 对照：所有样本都用训练集 EEG 向量的平均方向 |
| `val_gap_shuffled`、`val_gap_meanvec` | 对照损失 − 真实损失。大于 0 才说明 soft prompt 带了这个样本自己的信息 |
| `trsub_loss`、`trsub_tok_acc` | 固定的 740 个训练样本上的损失和 token 准确率 |
| `gen_gap` | `val_loss − trsub_loss`，越大说明过拟合越重 |
| `soft_norm_mean`、`soft_norm_std` | 验证集 soft prompt 向量的长度（均值、标准差）；可与 `summary.json` 的 `embed_norm_median` 对照 |
| `soft_pair_cos` | 验证集 soft prompt 两两之间的平均余弦；接近 1 表示所有样本得到几乎相同的 soft prompt |
| `sample_object_rate` | 16 个固定样本生成的描述里说出物体名的比例（样本少，只看趋势） |
| `is_best` | 这次评估是否刷新了最好值 |

### `summary.json` 里与解释有关的字段

| 字段 | 含义 |
|---|---|
| `validation_best.loss` / `loss_shuffled_eeg` / `loss_mean_vector` / `loss_no_eeg_prompt` | 最好的 Adapter 在验证集上的损失，以及三个对照 |
| `validation_best.frac_samples_real_better_than_shuffled` | 真实 EEG 的损失低于打乱 EEG 的样本比例（没有信息时约 0.5） |
| `validation_best.before_training_loss` | 训练前（初始 Adapter）的验证损失 |
| `generation_best.real` / `shuffled_eeg` | 生成描述的统计：`object_rate`（说出物体名的比例）、`f1_mean`（与参考描述的词重合 F1）、`n_distinct`（不重复的描述条数）、平均词数 |
| `generation_best.mean_vector_caption` | 用平均向量生成的那一句（模型“默认会说什么”） |
| `frozen` | LLM 可训练参数个数（应为 0）、训练前后 LLM 权重校验值是否相同 |
| `adapter.init_scale`、`adapter.embed_norm_median` | 初始化时权重乘的系数、LLM 词向量长度的中位数 |
| `train.sec_per_step`、`train.gpu_mem_peak_gb` | 每步耗时（含评估）、显存峰值 |

`val_captions.csv` 的列：`cond_idx`、`concept`、`img_relpath`、`reference`、`generated`、`generated_shuffled`、
`shuffled_from_cond_idx`、`n_tok`、`nll_per_tok`、`nll_per_tok_shuffled`、`nll_per_tok_meanvec`、`object_hit`、
`object_hit_shuffled`、`f1`、`f1_shuffled`。两条路线的行顺序相同，可以按行配对比较。

## 阶段⑦：`results/stage7/<subject>/<tag>/`

| 文件 | 粒度 | 进 git | 用途 |
|---|---|---|---|
| `<运行名>/test_captions.csv` | 每个测试条件 | ✅ | 生成的描述、长度、停止原因、平均 token 对数概率；打乱 EEG 时的同样几列 |
| `<运行名>/summary.json` | 每条路线 | ✅ | 来源（Adapter 和 EEG checkpoint 的 SHA-256、提示词、解码设置）和文字统计 |
| `comparison.md` | 每个 tag | ✅ | 两条路线的文字统计对照（只是描述生成结果，不是评估） |
| `generation.json`、`generate.log` | 每个 tag | ✅ | 这次生成用到的文件清单、文本日志 |
| `../test_generations.jsonl` | 每次生成一行 | ✅ | 测试集生成的台账 |
| `<运行名>/test_generation.npz` | 每条路线 | ❌ 留在服务器 | `z_eeg`（200×768）、`soft_prompt`（200×3584）、`token_ids`、`perm`（打乱配对） |

`test_captions.csv` 的列：`cond_idx`、`concept`、`img_relpath`、`generated`、`n_tokens`、`stop_reason`（`end_token` 或 `length_limit`）、
`mean_logprob`（每个生成 token 的平均对数概率，含结束符）、`object_hit`（描述里是否出现物体名，整词匹配）、`generated_shuffled`、
`shuffled_from_cond_idx`、`n_tokens_shuffled`、`stop_reason_shuffled`、`mean_logprob_shuffled`、`object_hit_shuffled`。
两条路线的行顺序相同，也和阶段⑤的 `test_ranks.csv`、`metadata/captions/qwen25vl7b_test.csv` 的行顺序相同（都按 `cond_idx`）。

`summary.json`：`text_real` / `text_shuffled_eeg`（条数、不重复条数、平均词数、被结束符停下的条数、与平均向量那一句相同的条数、
出现最多的一句、`object_rate`）、`identical_to_shuffled`（真实 EEG 与打乱 EEG 生成了同一句的条数）、`mean_vector_caption`、
`decoding.identical_to_hf_generate`、`max_abs_diff_to_stage5_vectors`、`soft_prompt`（长度均值、两两平均余弦）。

## 阶段⑧：`results/stage8/<subject>/<tag>/`（全部进 git）

| 文件 | 粒度 | 用途 |
|---|---|---|
| `final_report.md` | 每个 tag | 最终对比：测试集检索（阶段⑤）、验证集 Adapter 损失（阶段⑥）、测试集描述评估、配对差值 |
| `metrics_table.md` | 每组描述 | 各指标的平均值 |
| `paired_stats.md` / `.json` | 每组比较 | 同一批测试条件上的平均差值和 95% bootstrap 区间（真实 − 打乱、真实 − 同一句、A − B） |
| `per_caption.csv` | 每组 × 每个测试条件（8 × 200 行） | 每一句的每个指标，画分布、按概念汇总、和阶段⑤的检索排名对齐都用它 |
| `text_metrics.csv`、`clipscore.csv`、`judge.csv` | 同上 | 三个部分各自的原始结果；`judge.csv` 含评分模型的原始回答 |
| `summary.json`、`parts_info.json` | 每个 tag | 平均值、标准差、包版本、评分模型和提示词、BERTScore 的实现方式、参考描述和生成描述文件的 SHA-256 |
| `../test_evaluations.jsonl` | 每次评估一行 | 台账 |

`per_caption.csv` 的列：`system`（如 `contrastive:real`、`mse:shuffled`、`contrastive:constant`、`anchor:reference_shuffled`、
`anchor:reference`）、`route`、`kind`、`cond_idx`、`concept`、`reference`、`candidate_raw`（原句）、`candidate`（清理后，用于文本指标）、
`object_hit`、`bleu1`、`bleu4`、`rouge1`、`rouge2`、`rougeL`、`meteor`、`bertscore_f1`（都是 0–1）、`clip_cos`、`clipscore`、
`judge_raw`、`fluency`、`adequacy`（1–5）。表格里 BLEU、ROUGE、METEOR 乘了 100。

## 以后可以直接画的图

| 想看什么 | 用哪个文件 |
|---|---|
| 学习率日程、逐步损失是否震荡 | `steps.csv` |
| 是否过拟合 | `metrics.csv`：`trsub_top5` 对 `val_top5`，`train_loss` 对 `val_loss` |
| 路线 B 是否塌缩到平均向量 | `metrics.csv` 的 `val_emb_mean_norm`、`val_pair_cos`，对照 `summary.json` 的基线 |
| 哪些概念容易/难解码 | `val_ranks.csv` 按 `concept` 汇总 `rank` |
| 检索错成了什么（语义相近？） | `val_ranks.csv` 的 `top5_concepts` |
| EEG 向量的结构（t-SNE / UMAP） | `val_predictions.npz` 的 `z_eeg` |
| 测试集上哪些概念能被解码、错成了什么 | 阶段⑤的 `test_ranks.csv`、`test_errors.md` |
| 得分矩阵热力图、按概念聚类 | 阶段⑤的 `test_similarity.csv` |
| 对应表有没有错位 | 阶段⑤ `test_summary.json` 的 `controls.cyclic_shift.top1.curve` |
| 两个模型谁更好、差异是否可信 | 阶段⑤的 `comparison.md`（配对检验和置信区间） |
| 哪些电极、哪些时间段重要 | `best.pt` 里 `encoder.tsconv.4.weight`（空间卷积，40×40×63×1）和 `encoder.tsconv.0.weight`（时间卷积，40×1×1×25）；电极名在 `stage1_audit.json` 的 `ch_names` |
| Adapter 训练曲线；EEG 信息有没有进到 LLM | 阶段⑥ `metrics.csv`：`val_loss` 对 `val_loss_shuffled`、`val_loss_meanvec` |
| Adapter 是否过拟合 | 阶段⑥ `metrics.csv` 的 `trsub_loss` 对 `val_loss`（`gen_gap`） |
| 不同样本得到的 soft prompt 是否几乎一样 | 阶段⑥ `metrics.csv` 的 `soft_pair_cos`；`val_captions.csv` 里 `generated` 的重复次数 |
| 生成的描述怎样随训练变化 | 阶段⑥ `samples.jsonl` |
| 哪些概念的描述更接近参考 | 阶段⑥ `val_captions.csv` 按 `concept` 汇总 `nll_per_tok`、`f1`、`object_hit` |
| 测试集上生成了什么、和物体有没有关系 | 阶段⑦ `test_captions.csv`（与阶段⑤ `test_ranks.csv` 按行对齐，可以看“检索排名靠前的条件，描述是否更沾边”） |
| EEG 换掉以后描述变不变 | 阶段⑦ `test_captions.csv` 的 `generated` 对 `generated_shuffled` |
| 生成的描述质量、EEG 有没有贡献 | 阶段⑧ `per_caption.csv`：同一个 `cond_idx` 上比较 `:real`、`:shuffled`、`:constant` |
| 评分模型给了哪些句子高分 | 阶段⑧ `per_caption.csv` 按 `adequacy` 排序；原始回答在 `judge.csv` |
