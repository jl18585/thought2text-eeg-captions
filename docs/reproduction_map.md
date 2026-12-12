# 论文 → 实现 复现对照表

更新：2026-11-26（协议 `b2t_v2`，修订 2）。本表取代 `report/reproduction_comparison_table.md`（该文件保留作历史记录，其中若干说法与一手来源不符，见本文第 6 节）。

**项目定位：NICE 风格编码与 Thought2Text 核心生成流程的移植和工程整合。** 不是任何一篇论文的严格复现，也不声称数值复现。主复现基线是 k = 1 的 `all_final`（图片特征预训练的线性 Adapter → 同一个 Adapter 在 EEG 特征上继续训练 → 训练提示词带真标签、推理提示词带 EEG 预测标签）；k = 1 只让接口更接近 Thought2Text，不能据此说“完整严格复现”，剩余偏离逐项列在第 2 节。

本表里关于原方法的每一条，都来自下列来源的原文或作者代码；作者代码的结论注明了提交号。没有在本次核对中取到原文的地方单独标出。

| 论文 | 版本与链接 | 作者代码（核对时的提交） |
|---|---|---|
| NICE-EEG：Song et al., *Decoding Natural Images from EEG for Object Recognition*, ICLR 2024 | arXiv:2308.13234v3（2024-04-04）https://arxiv.org/abs/2308.13234 | https://github.com/eeyhsong/NICE-EEG ，`a7709d8`（2025-07-18） |
| Thought2Text：Mishra et al., NAACL Findings 2025 | arXiv:2410.07507v2（2025-02-10）https://arxiv.org/abs/2410.07507 | https://github.com/abhijitmishra/Thought2Text ，`475eb89`（2025-02-07） |
| 数据发布方的预处理脚本（本项目下载的 250 Hz 数据来自该仓库对应的 Hugging Face 数据集） | — | https://github.com/dongyangli-del/EEG_Image_decode ，`49cb3a2`，`EEG-preprocessing/` |
| NVOL：Wang, Wu, Li, *EEG-based Visual Retrieval and Reconstruction: From Neurally Visible Optimal Layer to Hierarchical Diffusion Generation* | arXiv:2609.02582v1（2026-09-02）https://arxiv.org/abs/2609.02582 | 未核对代码 |
| 中间层对齐的相关工作：Du et al., *Deep Models, Shallow Alignment* | arXiv:2601.21948 | 未核对代码 |
| MindEye：Scotti et al., NeurIPS 2023 | arXiv:2305.18274v2 | 未核对代码（只用到摘要层面的结构） |
| CapDec：Nukrai, Mokady, Globerson, EMNLP Findings 2022 | arXiv:2211.00575 | 未核对代码（只用到摘要层面的做法） |

## 复现层级的定义

| 层级 | 含义 | 能说什么 |
|---|---|---|
| 数值复现 | 数据、评测和关键设置足够一致 | 可以讨论与原文分数的接近程度 |
| 核心方法复现 / 方法移植 | 保留主要方法，数据集、骨干、LLM 或评测有变化 | 只能说方法在新条件下的表现，不与原文分数比高低 |
| 工程整合 | 把两篇论文的部件接成一个系统 | 系统能跑通、各段的贡献可查 |
| 项目改进 | 统一基线上的有限修改 | 相对本项目自己的基线的差值 |

**本项目没有任何一项达到“数值复现”。** 原因见各表的“偏离原因”列；最主要的三条：NICE-EEG 的测试候选不是测试图片本身而是同概念其他图片的平均特征；Thought2Text 用的是另一个数据集（40 个已见类别、128 通道、单试次）和另一种 EEG 编码器；Thought2Text 推理时的标签来自闭集分类器，这里来自候选图库上的检索。

## 1. NICE-EEG

| 项 | 原论文 / 作者代码 | 当前实现（代码位置） | 是否已运行 | 偏离与原因 | 层级 |
|---|---|---|---|---|---|
| 预处理 | 0–1000 ms 分段，刺激前 200 ms 基线校正，降到 250 Hz，保留全部 63 个电极，只用训练数据拟合的多变量噪声归一化（MVNN）；代码里先取 −0.2…1.0 s 共 300 点，再去掉前 50 点 | 不重做预处理，直接用发布方按同一脚本处理好的文件；本仓库只做重复试次平均（`src/b2l/data/preprocess.py`） | 是（阶段①②，2026-11-22） | 预处理由发布方完成，未在本仓库重跑，MVNN 是否执行只能以脚本为据 | 沿用 |
| 时间轴 | 同上：保存的 `times` 是 300 个点，数据是去掉前 50 点后的 250 点 | 阶段①把“300 对 250”记为警告，按 0–996 ms 理解（`metadata/sub-01/stage1_audit.md`） | 是 | 现在有脚本依据：NICE-EEG 与发布方仓库的 `preprocessing_utils.py` 都是 `sorted_data[:, :, :, 50:]`，而 `times` 原样保存。数据第 i 个点对应刺激后 i × 4 ms | 已核实 |
| 试次平均 | 训练每个条件 4 次重复取平均，测试 80 次取平均 | 相同 | 是 | 无 | 一致 |
| EEG 编码器 TSConv | 时间卷积 1×25（40 个）→ 平均池化 1×51、步长 5 → BN、ELU → 空间卷积 63×1 → BN、ELU、Dropout 0.5 → 1×1 卷积 → 展平 1440 | 相同（`src/b2l/models/eeg_encoder.py` 的 `TSConvEncoder`） | 是 | 权重初始化不同：作者代码用 N(0, 0.02)，本实现用 PyTorch 默认值 | 一致（初始化除外） |
| EEG 投影层 | Linear 1440→768，残差（GELU、Linear 768→768、Dropout 0.5），LayerNorm | 相同（`EEGProjector`） | 是 | 无 | 一致 |
| 图像侧 | 冻结的 CLIP ViT-L/14 图像嵌入；论文算法里图像特征归一化后直接使用。作者代码定义了 `Proj_img`，但它的 `forward` 直接返回输入 | 冻结的 `openai/clip-vit-large-patch14` 投影后 768 维嵌入，归一化后直接使用 | 是 | 无 | 一致 |
| 损失 | 对称交叉熵（EEG→图像、图像→EEG 平均）。论文写温度可学习；作者代码里 `logit_scale` 初值 log(1/0.07)，但没有交给优化器，等于固定 τ = 0.07 | 对称 InfoNCE，固定 τ = 0.07（`src/b2l/losses.py`） | 是 | 与作者代码的实际行为一致，与论文文字（可学习）不同 | 一致（按代码） |
| 优化 | Adam，lr 2e-4，β = (0.5, 0.999)，batch 1000，200 轮，无学习率日程 | Adam，β 相同，**batch 128，最多 40 轮，余弦日程 + 预热，学习率在 4 个值里按验证集挑** | 是 | 训练预算和 batch 不同（对比损失的负样本数随 batch 变） | 方法移植 |
| 验证与选模 | 每次运行随机取 740 个训练条件作验证，按验证损失最小保存 | 固定划分文件；选模按验证集 Top-5。历史运行（`v2_40ep`）是条件级划分，协议 `b2t_v2` 改为**概念级**划分（74 个概念 × 10 张） | 历史：是；`b2t_v2`：是（2026-11-26，tag `b2t_v2_final`） | 概念级验证更接近零样本测试；原方法的条件级验证里验证概念在训练中出现过 | 方法移植 |
| 测试候选 | **每个测试概念的“模板”：同概念、未在 EEG 实验中出现过的若干张图片的特征平均**（论文正文；代码 `center_clip.npy`，由 `get_center_images.py` 从 THINGS 原库取同概念其他图片） | 200 张测试图片**自身**的 CLIP 特征 | 是 | 候选不同，200 选 1 的数字不可与原文直接比较 | 评测不同 |
| 报告的结果 | 被试内 200 选 1：NICE 平均 Top-1 13.8% / Top-5 39.5%，Subject 1 为 12.3% / 36.6% | 统一协议下（候选 = 测试图片自身）：`b2t_v2`（概念级划分）Top-1 15.5% / Top-5 42.0%；历史运行 `v2_40ep`（条件级划分）17.5% / 43.5% | 是 | 候选、训练预算、选模都不同；**不能说“超过原文”** | 不可比 |
| 空间模块 SA / GA | 可插拔的自注意力 / 图注意力模块（NICE-SA、NICE-GA） | 未实现 | — | 不在范围内 | 未复现 |
| 时间、频带、电极分析 | 100–600 ms 最有用等分析 | 未复现；历史的时间窗实验见第 4 节 | — | 不在范围内 | 未复现 |

### NICE 的两套评测协议分开报告

| | 候选图库 | 本项目是否实现 | 用在哪里 |
|---|---|---|---|
| NICE 原协议 | 每个测试概念一个“模板”：同概念、未在 EEG 实验中出现的其他图片的特征平均（`center_clip.npy`） | **没有实现**（模板图片来自 THINGS 原库，不在本项目的数据里） | 只用来说明原文数字的含义 |
| 统一协议（本项目） | 被评测划分自己的图片（测试 200 张，验证 740 张） | 是 | 本项目内所有系统之间的比较、标签预测的候选图库 |

两套候选图库下的 200 选 1 不是同一个任务。本项目的检索数字只在统一协议内互相比较，不与 NICE 原文的数字比高低，也不把两套协议的分数写进同一张表。若以后补做原协议，另开一张表、另起标识。

## 2. Thought2Text

核对对象：论文 arXiv:2410.07507v2 与作者代码 `475eb89`（`finetune_llm.py`、`model.py`、`datautils.py`、`args.py`、`inference*.py`、`eval/`）。“当前实现”指协议 `b2t_v2` 的 k1 组（`--group k1`），即主复现基线 `all_final` 这条线；除“软提示个数”一行外，k16 组的实现完全相同。运行状态见 `docs/experiment_manifest.md`；结果在 `report/technical_report.md` 第 5 节（sub-01 测试集，探索性）。

### 2.1 逐项对照：原方法 → 当前实现 → 是否一致 → 偏离原因

| 项 | 原方法（论文 / 作者代码） | 当前实现（代码、配置） | 是否一致 | 偏离原因 |
|---|---|---|---|---|
| **训练阶段** | 三段。阶段 1：训练 EEG 编码器；阶段 2：用图像嵌入训练投影层；阶段 3：同一个投影层换成 EEG 嵌入继续训练（`finetune_llm.py`，阶段 2 可用 `--no_stage2` 跳过） | 阶段 1 换成 NICE 风格对齐（M4）；阶段 2 = `img_final_label`；阶段 3 = `all_final`（`adapter.init_from: img_final_label`，同一个 Adapter 继续训练） | 阶段 2、3：**一致**；阶段 1：**不一致** | 阶段 1 见下一行。阶段 2 → 3 的衔接方式相同 |
| 阶段 1 的 EEG 编码器 | ChannelNet，输出 512 维；损失 = 与 CLIP ViT-B/32 图像嵌入的 MSE + 40 类分类交叉熵（论文各乘 0.5，代码直接相加）；分类头的预测在推理时进入提示词 | TSConv + 投影层，对称 InfoNCE 对齐 CLIP ViT-L/14 最终层（768 维）；没有分类头 | **不一致** | 项目的设定就是把 NICE 风格编码器接到 Thought2Text 的生成流程上；测试概念未见，闭集分类头无从训练。**MSE 路线（`align_final_mse`）只是几何对照，不是 Thought2Text 的阶段 1**：原方法的 MSE 与分类联合训练，这里没有分类项，也不为 MSE 向量训练描述系统 |
| **冻结范围** | 阶段 2、3 只训练 `mm_proj`（一个 `nn.Linear`）。LLM：`set_gradients(model.llm, False)`；LoRA 是默认关闭的开关（`--use_lora`）。EEG 编码器冻结；CLIP 只提供嵌入 | 只训练线性 Adapter；LLM（Qwen2.5-7B-Instruct）、CLIP、训练好的 EEG 编码器全部冻结（EEG / 图片向量先导出成缓存，训练时不经过编码器） | **一致** | — |
| **软提示（投影后的位置）个数** | 1 个：`mm_embeds.unsqueeze(1)`，一个嵌入经线性层后占一个位置 | k1 组：1 个（`D → 1 × 3584`）。k16 组：16 个 | k1：**一致**；k16：不一致 | k16 是工程扩展，单独成组，不作为论文方法对照 |
| 投影层的输入 | 阶段 2：CLIP ViT-B/32 图像嵌入（512 维，取自素描化的图片）；阶段 3：EEG 编码器的 512 维输出 | 阶段 2：CLIP ViT-L/14 最终层图像嵌入（768 维，原图）；阶段 3：EEG 向量（768 维）；都先单位化 | **不一致** | CLIP 型号跟随 NICE 风格编码器的对齐目标；单位化是对比学习向量的惯例。没有做素描化 |
| **提示词** | system：`You are a helpful assistant.`；user：`<image> <label_string> Describe this image in one sentence:`，`<image>` 处换成投影后的嵌入；用 LLM 自带的对话模板 | system 相同；user：`[软提示] [标签] Describe this image in one sentence:`；用 Qwen 自带的对话模板（`base.yaml` 的 `prompt`，`label_path.user_content`） | **一致** | 细节差别：原代码训练时嵌入后的文本带前导空格、推理时 `strip()` 掉；这里训练和推理用同一种拼法（软提示后直接接“标签 + 空格 + 指令”） |
| **训练时的标签** | 真标签（阶段 2、3 都是） | 真标签（`ground_truth_labels`，只进训练提示词） | **一致** | — |
| **阶段 3 的样本筛选** | `datautils.Filter`：只保留分类器预测标签 = 真标签的训练样本 | 默认不筛选（`labels.train_filter: none`）；筛选开关 `predicted_correct` 已实现但不属于本协议；训练图库上“检索标签正确”的比例每次都记录在 `summary.json`（实测 10.6%：15,800 个训练样本里约 1,670 个） | **不一致** | 原方法的筛选依赖闭集分类器在训练集上的预测。这里的标签来自检索，而训练图片正是对齐训练用过的正样本，训练图库（15,800 张）也比推理时的候选图库（200 张）大得多，训练图库上的检索正确率不是推理时标签质量的估计，按它筛选的含义与原方法不同；照搬还会把阶段 3 的训练数据减到原来的约十分之一。比例照常记录，是否另跑筛选版留作后续 |
| **推理时的标签** | 阶段 1 分类器对 EEG 的预测（40 类闭集） | 检索：`EEG 向量 → 候选图库里每张图片的余弦 → 最相似的一张 → 它的概念名`（`label_path.predict_labels`）。候选图库 = 被评测划分自己的图片（测试 200 张 / 200 个概念） | **不一致**（来源都是 EEG，机制不同） | 测试概念在训练中未出现，没有可用的闭集分类器。这是“有候选图库”的设定：标签只可能是图库里出现的 200 个概念名之一。测试真标签不进入正常推理，只出现在 `ref:oracle_label` |
| **损失覆盖范围** | `prepare_inputs` 里标签覆盖嵌入之前和之后的全部文本（system、标签、指令、描述），只有嵌入位置不计 | 默认只在参考描述的 token 和结束符上算（`loss_scope: caption`）。可选对照 `img_final_label_t2tloss` → `all_final_t2tloss`：软提示之后的全部文本都计入（`prompt_and_caption`） | 默认：**不一致**；可选对照：**一致**（等价） | 默认不让模型为复述提示词得分，验证损失也只看描述，便于与无标签系统对齐。可选对照里软提示之前的文本不计入：因果注意力下那部分损失与 Adapter 无关，对它的梯度为零，所以与原做法等价 |
| **优化** | `Trainer`：batch 16，梯度累积 4，阶段 2、3 各 5 轮，lr 2e-5，`adamw_hf`（8-bit 加载时 `paged_adamw_8bit`），weight decay 0.001，max_grad_norm 0.3，warmup_ratio 0.3，constant 日程 | AdamW，batch 32，每阶段最多 5 轮（按验证损失早停、选检查点），lr 2e-4，余弦日程 + 100 步预热，weight decay 0，梯度裁剪 1.0，bfloat16 | **不一致** | 沿用本项目已验证过的线性层训练配方；数据规模、精度设置（bfloat16 对 8-bit）和验证方式都不同，原超参没有直接照搬。检查点按概念级验证集的描述 NLL 选 |
| **解码（ALL）** | `inference.py`：`do_sample=False, max_new_tokens=100, repetition_penalty=1.1`，以嵌入作为输入（惩罚只作用于已生成的 token） | 贪心，`repetition_penalty=1.1`，同样只作用于已生成的 token；最多 24 个新 token；KV-cache 批量实现，与 `transformers.generate` 逐 token 对照过 | 规则：**一致**；长度上限：不一致 | 参考描述只有 4–9 个词，24 个 token 足够结束；上限只影响不产生结束符的退化输出 |
| **解码（三个消融）** | `inference_only_eeg.py`、`inference_chance.py`、`inference_chance2.py` 都没有写 `do_sample=False`，实际按 LLM 默认生成配置采样；`repetition_penalty=1.1` | 与 ALL 完全相同的贪心解码 | **不一致** | 原代码里 ALL 与消融的解码方式不同，差值里混入了采样的影响。这里四个设置只差输入，解码相同 |
| **ALL 的实现** | 三个阶段训练出的模型，推理时给 EEG 嵌入 + 预测标签 | `all_final` 的 `ALL`：EEG 向量 + EEG 预测标签 | **一致**（在上面各行的偏离之内） | — |
| **ONLY_OBJ 的实现** | **同一个模型**，`model.llm.generate(input_ids)`：只有文本，没有嵌入；提示词里字面的 `<image>` 还留着 | 同一个 `all_final` Adapter，推理时不给软提示，提示词里只有预测标签和指令 | **不一致**（细节） | 去掉了字面的 `<image>`：它不是 Qwen 的特殊 token，留在提示词里只是一串无关字符 |
| **ONLY_EEG 的实现** | **同一个模型**，推理提示词去掉标签，只给嵌入（`inference_only_eeg.py`） | 同一个 `all_final` Adapter，推理时给 EEG 向量、不给标签 | **一致** | 注意：训练时就不带标签的 `eeg_final` 是另一个系统，**不是**原文的 ONLY_EEG（见 2.2） |
| **OBJ+RAND_EMB 的实现** | **同一个模型**，EEG 嵌入换成 `torch.rand`（[0,1) 均匀分布、同形状），仍经过 `mm_proj`；标签照给 | 同一个 `all_final` Adapter，输入换成 `torch.rand` 的均匀随机向量并缩放到单位长度，仍经过 Adapter；标签照给 | **不一致**（尺度） | 这个 Adapter 只见过单位长度的输入，所以把随机向量缩放到相同的长度；分布形状与原代码相同 |
| **NO_STAGE2 的实现** | 另训一个模型：跳过阶段 2，投影层直接在 EEG 嵌入上训练 | `all_final_nostage2`：Adapter 从随机初始化直接做阶段 3，其余与 `all_final` 逐项相同（`b2t.py check` 核对两份配置只差 `init_from`）；无标签系统另有 `eeg_final_nostage2` | **一致** | — |
| 消融是推理还是训练 | ALL / ONLY_OBJ / ONLY_EEG / OBJ+RAND_EMB 是同一个 `_all` 模型的四种推理；只有 NO_STAGE2 需要另训 | 相同：四组描述由一个 Adapter 在一次生成里写出（`test_captions.csv` 的 `paper_ablation = 1`） | **一致** | — |
| 数据 | CVPR2017 EEG 数据集：6 名被试，128 通道，40 个类别 × 50 张图，0.5 s 单试次；训练 / 验证 / 测试的类别相同 | THINGS-EEG2 sub-01：63 通道，训练 1,654 个概念、测试 200 个未见概念，测试为 80 次平均 | **不一致** | 项目的数据集。已见类别 vs 未见概念、单试次 vs 平均，这两点使任何分数都不能与原文相比 |
| 参考描述 | GPT-4 为每张图写一句，人工抽查 | Qwen2.5-VL-7B 看图 + 物体名写一句（`qwen25vl7b_simple`），未人工逐条核对 | **不一致** | 没有 GPT-4 标注；物体名给了描述模型，所以参考描述几乎都含物体名 |
| LLM | LLaMA-3-8B、Mistral-7B-v0.3、Qwen2.5-7B 三个 | 只有 Qwen2.5-7B-Instruct | 部分一致 | 计算预算 |
| 文字指标 | 逐句 BLEU、ROUGE、METEOR、BERTScore（评测 notebook） | 相同算法（`src/b2l/text_eval.py`） | **一致** | 用已存的历史描述重算，与存档逐句差值最大约 1e-16 |
| 流畅度 / 充分性 | LLM 打 1–5 分；论文写 GPT-4，notebook 里是 `gpt-4o` | 本地 `microsoft/phi-4` | **不一致** | 没有 GPT-4 接口；未与人工评分对照 |
| 报告的结果 | 论文表 2。Qwen2.5-7B：ONLY_EEG ROUGE-1 25.2、充分性 1.10；ALL 26.4、1.28。Mistral-7B：ALL 30.6、1.65（Qwen 几行在 arXiv 的 HTML 版里排版错位，数值按行序对应，引用前请对照 PDF） | `b2t_v2` 的结果见技术报告第 5 节和 `results/b2t/sub-01/<tag>/eval/tables.md`。历史运行见 `results/unified/legacy/tables.md` | 不可比 | 数据集、类别设定、参考描述、评分模型都不同，**跨数据集的分数接近或更高不说明超过原文** |
| EEG 分类准确率 | 论文表 4：各被试 0.53–0.63 | 无分类器；对应的量是检索标签在候选图库上的准确率 | 不可比 | 40 类闭集分类与 200 张候选图片上的检索不是同一个任务 |

小结：**一致**的是阶段 2 → 3 的流程、冻结范围、一个投影位置（k1）、提示词、训练用真标签、四个消融是同一模型的推理设置、NO_STAGE2 另训、文字指标算法。**不一致**且影响解释的是：EEG 编码器与阶段 1、数据集与类别设定、推理标签的来源机制、阶段 3 不筛选、优化配方、默认的损失范围、评分模型。所以它是“核心生成流程的移植”，层级是“方法移植 / 工程整合”。

### 2.2 `eeg_final` 不是原文的 ONLY_EEG

| | 训练时的提示词 | 推理时的提示词 | 是什么 |
|---|---|---|---|
| `all_final` 的 `ONLY_EEG` | 带真标签 | 不带标签 | 原文定义的 ONLY_EEG：带标签训练的模型在推理时去掉标签 |
| `eeg_final` 的 `eeg:real` | 不带标签 | 不带标签 | 独立的无标签工程基线，原文没有这个设定 |

两者的 Adapter 不同、训练目标不同，报告里分开写、分表列（`tables.md` 的“论文设置”与“无标签系统”两节）。协议里有一条两者之间的配对比较，用来回答“推理时去掉标签”与“从头就不用标签”差多少；它不是对原文任何一行的复现。

### 2.3 历史名称 → 新名称

历史结果原样保留在各自的协议和目录下，不改名、不重算进新表；下表只说明“它相当于现在的哪一类系统”。

| 历史名称（协议） | 它实际是什么 | 现在对应 | 能不能叫 ONLY_EEG |
|---|---|---|---|
| `v1_qwen25_7b`（`main`，协议 `main_v1`） | 无标签训练和推理，无图片预训练，k = 1 | 与 `eeg_final_nostage2` 同类 | 不能 |
| `v2_imgpre_qwen25_7b`（`main_v1`） | 无标签，图片预训练 → EEG，k = 1 | 与 `eeg_final` 同类 | 不能 |
| `v3s_img_k1` / `v3s_img_k16`（`main_v3s`） | 无标签的图片特征 Adapter | 与 `img_final` 同类 | — |
| `b2t_v1` 的 `eeg_final`（从未运行） | 无标签系统，16 个软提示 | k16 组的 `eeg_final` | 不能 |
| `b2t_v1` 的 `all_final` 及 `all:real`、`only_obj`、`only_eeg`、`obj_rand_emb`（从未运行） | 带标签系统及其推理设置 | `all_final` 的 `ALL`、`ONLY_OBJ`、`ONLY_EEG`、`OBJ+RAND_EMB` | `only_eeg` → `ONLY_EEG`：可以（推理消融） |
| `B4_t2t_only_eeg_k1`、`B5_t2t_only_eeg_k16`（`feat/repro-system` `8430f61`，未在 GPU 上运行） | 图片预训练 → EEG 适配，训练和推理都不带标签，k = 1 / 16；该分支称之为 “Thought2Text ONLY_EEG” | k1 / k16 组的 `eeg_final` | 不能 |
| `B6_t2t_all_k1`、`B7_t2t_all_k16`（同上） | 标签辅助系统，k = 1 / 16 | k1 / k16 组的 `all_final` | — |
| `B3_img_adapter_k1`（同上） | 无标签的图片 Adapter | k1 组的 `img_final` | — |

历史协议与 `b2t_v2` 的划分（条件级 / 概念级）、参考描述或提示词不同，所以历史分数不填进 `b2t_v2` 的任何表，历史权重也不复用。

## 3. 借鉴但不属于复现的方法

| 来源 | 原文做法 | 本项目借鉴了什么 | 借鉴范围与差别 |
|---|---|---|---|
| NVOL（arXiv:2609.02582） | 逐层筛选 CLIP ViT-H/14 的中间层，取检索最好的层（L10、L12、L14）；两阶段：EEG → 中间层（扩散先验），中间层 → 最终层（适配器）；用 CSLS | 改进 A：把对齐目标从最终层换成中间层，只在验证集上选层。历史分支的“两阶段桥接”和 CSLS 也来自这里 | 我们用 ViT-L/14 的 L10 / L14，不做多层融合，不用扩散先验。**中间层对齐、NVOL 这个名字、两阶段映射都不是本项目提出的** |
| *Deep Models, Shallow Alignment*（arXiv:2601.21948） | 系统比较了以中间层代替最终层作对齐目标 | 同上，作为改进 A 的依据 | 未复现其实验 |
| MindEye（arXiv:2305.18274） | 检索子模块（对比学习）与重建子模块（扩散先验）并行，各管一件事 | “排序用一个向量、落到图片空间用另一个向量”的思路（`main` 上的 `MapHead`、历史分支的桥接） | 只借了“两件事分开”的结构，没有用扩散先验，数据模态是 EEG 而非 fMRI |
| CapDec（arXiv:2211.00575） | **只用文本**训练：把 CLIP **文本**嵌入加噪声后解码回文本，推理时换成图像嵌入 | 改进 B：训练图片 Adapter 时给输入向量加噪声，让它容忍 EEG 向量的偏差 | 我们加噪的是**图像**嵌入，目的是迁移到 EEG 向量；与原文的“文本 → 图像”迁移方向不同 |
| CSLS（Conneau et al., 2018） | 用双方的 k 近邻平均相似度修正相似度，缓解 hubness | 检索与 Cap2Img 的附加结果 | 邻域统计来自被评测的查询和候选本身，是直推式的修正；与原始余弦结果并列报告，不作为主结果 |
| BLIP-2（Li et al., 2023） | 冻结视觉编码器和 LLM，只训练中间的桥接模块 | 只训练一个线性层的总体做法 | 我们的桥接模块是单个线性层，没有 Q-Former |

## 4. 历史分支 `feat/temporal-nvol-flow` 的定位

该分支的四个 Gate（时间窗 × 层、Flow 桥接、双流 Adapter、token 遮蔽）是探索性实验，配方与 NICE 风格基线同时差了至少九处（试次子集平均、通道 z-score、0–600 ms、自适应池化、可学习温度、SoftCLIP、优化器参数、权重衰减、选模指标）。它的结果只用于动机和历史诊断：

- 同一配方内只换目标层的比较是成立的：全窗口对 L10 的测试 Top-1 为 50.5%，对最终层为 15.0%（`results/exp_nvol/sub-01/nvol_v3_method4/test_eval/test_retrieval.md`）。这支持“中间层更容易从 EEG 检索”，是改进 A 的动机；它不是 NICE 配方下的结果。
- 时间窗没有带来可靠差别：早 / 晚 / 全窗口对 L10 的 Top-1 为 53.0% / 50.5% / 50.5%。
- 描述层面，双流正配相对单流最终层、混杂双流、反配都没有可靠差别（`results/unified/legacy/tables.md`）。

## 5. 分支核对：`feat/repro-system`

按实际远程状态核对（2026-11-26，`git ls-remote` + `git fetch`）：`feat/repro-system` 在 `8430f61`，包含前序提交 `cc46401`，与本分支的共同祖先是 `6cc6517`。它是同一任务的另一套独立实现（`src/b2l/repro_pipeline.py`、`label_prompt.py`、`configs/repro/`、`protocols/unified_protocol_sub01.yaml`），其中的测量都是在没有 GPU 的机器上用玩具模型做的，没有训练过任何 Adapter，所以没有可以带过来的权重或分数。

| 该分支的内容 | 处理 | 落在本分支哪里 |
|---|---|---|
| 左填充 + 显式位置的 KV-cache 批量贪心解码（`DynamicPromptCaptionLM.greedy_decode_batch`） | **移植做法**：位置按每一行的真实 token 计数（`position_ids = cumsum(attention) − 1`），已结束的行此后喂被屏蔽的填充 | `caption_systems.PromptLM.positions` / `_forward`，用于训练损失、参照解码、缓存解码三处；重复惩罚和新版 `transformers` 的缓存参数名是本分支原有的 |
| 它的解码等价性测试（GPT-2 与 Qwen2、三种提示词、混合提前结束） | **移植** | `tests/test_b2t_padding_real_model.py`；另加一条反向测试：关掉显式位置后，绝对位置模型的批内结果确实与单行不同 |
| 兼容性指纹 + 检查点 SHA-256 的复用校验（`verify_and_reuse_adapter`，11 个字段） | **移植做法并加宽字段**：逐字段比较、列出不一致项、核对检查点哈希；可用 `adapter.reuse_from` 指定来源，任何不一致即报错 | `b2t_run.training_fingerprint` / `fingerprint_mismatches` / `find_compatible_adapter`。字段比该分支多出：输入向量哈希、初始检查点哈希、损失范围、标签设置、完整训练配方、随机种子 |
| 协议文件、实验编号（B1–B7、A1–A4）、`configs/repro/`、`scripts/run_repro.sh`、报告与图 | **不合并** | 以本分支的定义为准；该分支原样保留，未改动 |
| 编号 B4 / B5“Thought2Text ONLY_EEG（k = 1 / 16）” | **不沿用这个叫法** | 它们是训练和推理都不带标签的系统，对应本分支的 `eeg_final`（k1 / k16），不是原文的 ONLY_EEG（见 2.3） |

## 6. 旧对照表（`report/reproduction_comparison_table.md`）里需要更正的说法

| 旧说法 | 核对结果 |
|---|---|
| Thought2Text “LoRA 微调 LLM” | 作者代码默认冻结 LLM，只训练线性投影；LoRA 是默认关闭的可选项 |
| “严格逐项复现 Thought2Text 全部 9 项指标” | 文字指标算法一致；流畅度 / 充分性的评分模型换成了 Phi-4，不是严格复现 |
| “完整复现 NICE-EEG” | 结构一致；训练预算、batch、选模、测试候选都不同，属于方法移植 |
| CapDec “在干净图像嵌入上加噪训练” | CapDec 是只用文本训练，加噪的是文本嵌入 |
| MindEye “揭示对比损失与 MSE 的几何冲突” | 未在原文中核到这一表述；可核实的是它把检索与重建分成两个子模块 |
| “Top-1 飙升至 53.0%”作为相对 NICE 的提升 | 这是另一套配方下、已多次查看的测试集上的数字；与 `main` 的 17.5% 不在同一协议 |
| 文件链接指向 `/path/to | 本地路径，已失效 |
