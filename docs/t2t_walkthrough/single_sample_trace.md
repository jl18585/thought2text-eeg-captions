# Single-Sample End-to-End Trace（三条典型测试样本逐层追踪）

本文从 CVPR2017 全被试测试集（`N = 1,987`，`protocol=author`）中选取 **3 条跨模型、跨 5 变体精确对齐的真实测试样本**，逐层追踪同一条 EEG 信号如何穿过 **数据预处理 → Stage 1 ChannelNet → 线性 Projector → 冻结 LLM 输入嵌入 → 5 变体自回归解码**，从而直观展示系统的真实能力边界：

| 案例 | `sample_id` | `subject_id` | 刺激图 ID | 真实类别 → 预测类别 | 代表现象 |
|---|---:|---:|---|---|---|
| **案例一：正确生成** | `476` | `1` | `n02504458_2716` | `elephant` → `elephant` ✅ | 分类准确 + 风格对齐，Mistral/Qwen `ALL` 均获 `Ade=4/5`；但对比 `ONLY_EEG` 暴露其对标签的高度依赖 |
| **案例二：分类错误与上游传递** | `5` | `4` | `n03272562_4339` | `train` → `guitar` ❌ | 上游错标签强行劫持 `ALL` 生成吉他（`Ade=1`）；**但去掉标签后 Mistral `ONLY_EEG` 竟召回了“铁轨上的火车”（`Ade=3`）** |
| **案例三：类别正确但细节幻觉** | `48` | `4` | `n03063599_858` | `coffee mug` → `coffee mug` ✅ | 粗粒度类别完全正确，但数量、颜色与杯身文字全部丢失，LLM 编造出猫图案 / `"Indecision"` 等无依据细节（`Flu=5, Ade=1–2`） |

> 所有原始数值与生成文本均直接来自 [`results/t2t/walkthrough/all_predictions_unified.csv`](../../results/t2t/walkthrough/all_predictions_unified.csv) 与 [`diagnostics_summary.json`](../../results/t2t/walkthrough/diagnostics_summary.json)。

---

## 公共数据流与张量维度（三条样本共享同一条计算路径）

1. **输入与预处理**（[`dataset.py:slice_eeg`](../../src/b2l/t2t/dataset.py#L94-L100)）：
   - 原始试次为 `128 × T`（`450 <= T <= 600`，1 kHz，55–95 Hz 带通滤波）；
   - 截取 `[20, 460)` 时间窗并增维 → 输入张量 **`x_eeg`** 形状为 **`(1, 1, 128, 440)`**（`float32`）。
2. **Stage 1：ChannelNet 编码与 40 类分类**（[`channelnet.py:ChannelNetEncoder`](../../src/b2l/t2t/channelnet.py#L173-L200)）：
   - `FeaturesExtractor(x_eeg)` 经 4 层多尺度时间卷积 + 4 层空间卷积 + 4 个残差下采样块 + 末层卷积并展平；
   - `projector: Linear(encoding_size, 512)` 输出连续视觉语义表征 **`H_eeg`**，形状 **`(1, 512)`**（对齐 `openai/clip-vit-base-patch32` 素描图未归一化 `image_embeds`）；
   - `classifier: Linear(512, 40)` 输出 logits `(1, 40)`，经 `argmax` + `id2label` 得到文本标签 **`pred_label`**。
3. **Stage 2 & 3：线性 Projector 映射**（[`projector_lm.py:Thought2TextProjectorLM`](../../src/b2l/t2t/projector_lm.py#L221-L246)）：
   - **Mistral-7B-Instruct-v0.3**：`mm_proj = Linear(512, 4096)`（2,101,248 可训练参数），将 `(1, 512)` 映射并重塑为 **`H_mm`**，形状 **`(1, 1, 4096)`**（`bfloat16`）；
   - **Qwen2.5-7B-Instruct**：`mm_proj = Linear(512, 3584)`（1,838,592 可训练参数），将 `(1, 512)` 映射并重塑为 **`H_mm`**，形状 **`(1, 1, 3584)`**（`bfloat16`）。
4. **插入冻结 LLM 序列的位置**（[`projector_lm.py:_assemble_batch`](../../src/b2l/t2t/projector_lm.py#L248-L299)）：
   - 先用 chat template 渲染对话提示词（带 `add_generation_prompt=True`），在占位符 `<image>` 处切成 `prefix` 与 `suffix`（`protocol=author` 推理时对 `suffix` 执行 `.strip()`）；
   - 经冻结 LLM 的 `embed_tokens` 将 `prefix` 和 `suffix` 查表转为词向量 `(1, L_pre, D_llm)` 和 `(1, L_suf, D_llm)`；
   - 在位置 **`index = L_pre`**（紧跟 user 角色开头、紧挨 `pred_label` 之前）拼入 1 个连续向量 `H_mm`：
     $$\mathbf{E}_{\text{in}} = \bigl[\;\underbrace{\text{Emb}(\text{prefix})}_{(1,\,L_{\text{pre}},\,D_{\text{llm}})}\;\big\|\;\underbrace{\mathbf{H}_{mm}}_{(1,\,1,\,D_{\text{llm}})}\;\big\|\;\underbrace{\text{Emb}(\text{suffix})}_{(1,\,L_{\text{suf}},\,D_{\text{llm}})}\;\bigr] \;\in\; \mathbb{R}^{1 \times (L_{\text{pre}} + 1 + L_{\text{suf}}) \times D_{\text{llm}}}$$
   - 送入冻结 `llm.generate(inputs_embeds=E_in, max_new_tokens=100, repetition_penalty=1.1)` 解码。

---

## 案例一：正确生成（`sample_id = 476`）

### 1. 输入信息

| 字段 | 值 |
|---|---|
| `sample_id` / `subject_id` | `476` / `subject-1` |
| 刺激图片 ID / 集群路径 | `n02504458_2716`（`$B2L_ROOT/data/raw/thought2text/images/n02504458/n02504458_2716{.JPEG,_sketch.JPEG}`） |
| 真实类别 (`true_label`) | `elephant`（synset `n02504458`，类别 ID `35`） |
| 参考描述 (`reference`) | `"A large elephant with tusks and a long trunk, standing in a grassy field."` |
| EEG 输入张量形状 | `(1, 1, 128, 440)`（`float32`，切片 `[20:460]`） |

### 2. Stage 1 与 Projector 输出

- **Stage 1 输出**：`H_eeg` 形状 `(1, 512)`；分类器预测 `pred_label = "elephant"`（`cls_correct = 1` ✅）。
- **Projector 输出**：Mistral 路径 `(1, 512) -> (1, 1, 4096)`；Qwen2.5 路径 `(1, 512) -> (1, 1, 3584)`。

### 3. LLM 实际输入结构（`ALL` 变体）

```text
[system] You are a helpful assistant.
[user]   [H_mm (1 × D_llm 连续向量，位于 L_pre)] elephant Describe this image in one sentence:
[assistant] <开始生成>
```

> 对比其他变体：`ONLY_EEG` 删掉 `elephant`；`ONLY_OBJ` 删掉 `H_mm` 并在 `author` 协议下以纯文本保留字面 `"<image> elephant Describe this image in one sentence:"`；`OBJ+RAND_EMB` 将 `H_eeg` 替换为 `torch.rand(1, 512)`。

### 4. 同一样本的 2 LLM × 5 变体生成结果

| 模型 | 变体 | 生成文本（`prediction` 原始输出） | R1 | B1 | Phi4-Flu | Phi4-Ade | 标记 |
|---|---|---|---:|---:|---:|---:|---|
| **Mistral-7B-v0.3** | **`ALL`** | `A large elephant standing in a grassy field.` | **76.2** | **47.2** | 5 | **4** | `Exp=1 Pred=1` |
| | `NO_STAGE2` | `This is a picture of an elephant standing in a savannah.` | 34.8 | 34.6 | 5 | 3 | `Exp=1 Pred=1` |
| | `ONLY_EEG` | `A group of penguins standing on ice floes in a snowy landscape.` | 32.0 | 28.2 | 5 | 1 | `Exp=0 Pred=0` |
| | `ONLY_OBJ` | `Describe this image in one sentence:  an elephant standing on a grassy plain, with its large ears flapping gently in the wind.` | 41.2 | 31.8 | 5 | 4 | `Exp=1 Leak=1` |
| | `OBJ+RAND_EMB` | `The image depicts a majestic elephant standing in a lush, green savannah with its trunk raised.` | 35.7 | 37.5 | 5 | 4 | `Exp=1 Pred=1` |
| **Qwen2.5-7B** | **`ALL`** | `A large elephant standing in a grassy savanna with its trunk raised slightly.` | **61.5** | **57.0** | 5 | **4** | `Exp=1 Pred=1` |
| | `NO_STAGE2` | `I'm sorry, but you haven't provided an image for me to describe. Could you please share the image you're referring to?` | 0.0 | 0.0 | 5 | 1 | `Refuse=1` |
| | `ONLY_EEG` | `A lone giraffe standing in a grassy savannah with scattered trees.` | 50.0 | 41.5 | 5 | 2 | `Exp=0 Pred=0` |
| | `ONLY_OBJ` | `Describe this image in one sentence:\nassistant\n a large African elephant with detailed texture and realistic shading, standing against a blurred background.` | 41.2 | 36.4 | 4 | 3 | `Exp=1 Leak=1` |
| | `OBJ+RAND_EMB` | `I apologize, but there is no image attached or referenced in your request...` | 7.7 | 7.1 | 5 | 1 | `Refuse=1` |

### 5. 逐项解释

- **哪些信息正确**：Mistral `ALL`（`"A large elephant standing in a grassy field."`）与 Qwen2.5 `ALL` 精准命中了主体（`large elephant`）和典型生境（`grassy field / savanna`），并且输出简洁的一句话字幕格式（无 `"The image depicts..."` 冗余前缀），拿到 `Ade = 4/5` 与极高 ROUGE-1（`76.2` / `61.5`）。
- **哪些细节缺乏支持**：参考描述中的 `"with tusks"`（象牙）被漏掉；Qwen2.5 补充的 `"with its trunk raised slightly"` 属于语言先验补全，并非 EEG 直接证明的姿态。
- **消融揭示的真实机制**：即便在这个“教科书式成功”样本上，一旦撤掉预测标签（`ONLY_EEG`），Mistral 生成了完全无关的 `"penguins on ice floes"`，Qwen 生成了 `"giraffe"`；相反，仅给标签（`ONLY_OBJ`）或给标签加随机向量（Mistral `OBJ+RAND_EMB`）就已能拿到 `Ade = 4`。因此本条高分的主要来源是：**Stage 1 预测对了 `elephant`（提供核心语义）+ Stage 2/3 投影器（将 LLM 输出风格压成简短的 GPT-4o 字幕句式，并消除 Qwen 的拒答）**。

---

## 案例二：分类错误与上游错误传递（`sample_id = 5`）

### 1. 输入信息

| 字段 | 值 |
|---|---|
| `sample_id` / `subject_id` | `5` / `subject-4` |
| 刺激图片 ID / 集群路径 | `n03272562_4339`（`$B2L_ROOT/data/raw/thought2text/images/n03272562/n03272562_4339{.JPEG,_sketch.JPEG}`） |
| 真实类别 (`true_label`) | `train`（synset `n03272562`，类别 ID `37`） |
| 参考描述 (`reference`) | `"A train on the tracks with cargo cars behind it."` |
| EEG 输入张量形状 | `(1, 1, 128, 440)`（`float32`，切片 `[20:460]`） |

### 2. Stage 1 与 Projector 输出

- **Stage 1 输出**：`H_eeg` 形状 `(1, 512)`；分类器将 `train` **误判为 `pred_label = "guitar"`**（类别 ID `28`，`cls_correct = 0` ❌）。
- **Projector 输出**：Mistral `(1, 512) -> (1, 1, 4096)`；Qwen2.5 `(1, 512) -> (1, 1, 3584)`。

### 3. LLM 实际输入结构（`ALL` 变体）

```text
[system] You are a helpful assistant.
[user]   [H_mm (1 × D_llm，来自真实 train EEG)] guitar Describe this image in one sentence:
[assistant] <开始生成>
```

注意此时出现**模态冲突**：连续向量 `H_mm` 来自观看**火车**时的 EEG，但紧随其后的显式文本词却是错误预测的 **`guitar`**。

### 4. 同一样本的 2 LLM × 5 变体生成结果

| 模型 | 变体 | 生成文本（`prediction` 原始输出） | R1 | B1 | Phi4-Flu | Phi4-Ade | 标记 |
|---|---|---|---:|---:|---:|---:|---|
| **Mistral-7B-v0.3** | **`ALL`** | `A black electric guitar with a white pickguard and three single-coil pickups.` | 18.2 | 16.7 | 5 | **1** | `Exp=0 Pred=1` |
| | `NO_STAGE2` | `A black electric guitar with a white pickguard and three single-coil pickups.` | 18.2 | 16.7 | 5 | 1 | `Exp=0 Pred=1` |
| | **`ONLY_EEG`** | **`A red and white train on a track with snowy mountains in the background.`** | **41.7** | **35.7** | 5 | **3** | **`Exp=1 Pred=0`** |
| | `ONLY_OBJ` | `Describe this image in one sentence:  a close-up view of a classic acoustic guitar with a sunburst finish, featuring six strings and a soundhole.` | 6.5 | 4.2 | 5 | 1 | `Pred=1 Leak=1` |
| | `OBJ+RAND_EMB` | `This image depicts a close-up view of an acoustic guitar with its strings and the soundhole visible.` | 14.8 | 11.8 | 5 | 1 | `Exp=0 Pred=1` |
| **Qwen2.5-7B** | **`ALL`** | `A man with a guitar and a backpack standing in front of a brick wall.` | 17.4 | 13.3 | 5 | **1** | `Exp=0 Pred=1` |
| | `NO_STAGE2` | `I'm sorry, but there seems to be a typo in your request. There is no widely known image or concept called "Tetcodeguitar." Could you please provide more details or check the spelling?` | 0.0 | 0.0 | 5 | 1 | `Refuse=1` |
| | `ONLY_EEG` | `A man wearing a red shirt and blue jeans is holding an electric guitar.` | 8.3 | 7.1 | 5 | 1 | `Exp=0 Pred=1` |
| | `ONLY_OBJ` | `Describe this image in one sentence:\nassistant\n a classic acoustic guitar with a wooden body and a vibrant red finish, sitting on a plain background.` | 12.5 | 8.0 | 5 | 1 | `Pred=1 Leak=1` |
| | `OBJ+RAND_EMB` | `I'm sorry, but I don't see any image attached to your request...` | 0.0 | 0.0 | 5 | 1 | `Refuse=1` |

### 5. 逐项解释

- **上游分类错误如何完整传递到描述**：一旦 Stage 1 分类头把 `train` 错判成 `guitar`，显式文本 token `"guitar"` 在注意力中完全压倒了 1 个连续向量 `H_mm`。两个模型的 `ALL` 都流畅地编出吉他描述（Mistral：`electric guitar with a white pickguard...`；Qwen：`man with a guitar and a backpack...`），流畅度满分 `5/5`，充分性直接跌到最低分 `1/5`。这也与全体 837 条分类错误样本上 `ALL` 平均 `Ade = 1.01`、`ExpHit = 0.4%` 的统计完全一致。
- **本样本最惊人的额外证据（Mistral `ONLY_EEG`）**：当把错误标签 `"guitar"` 从提示词中拿掉时，Mistral `ONLY_EEG` 仅靠 `H_mm` 输出了 **`"A red and white train on a track with snowy mountains in the background."`**（`ExpHit = 1`、`Ade = 3`、`ROUGE-1 = 41.7`）！这说明 `H_eeg` 向量中确实保留了一定程度的“火车”视觉表征，但被上游 40 类硬分类头的错误标签硬覆盖了（这也印证了 Thought2Text 论文 Section 6.4 的观察，虽然此类现象在全体错分样本中仅占 `7.4%`）。
- **附带暴露的机制细节（Qwen2.5 `NO_STAGE2`）**：在未做 Stage 2 预热时，Qwen 把 `[H_mm]` + `"guitar"` 当成了一个乱码拼写词 **`"Tetcodeguitar"`** 并礼貌纠错，直观展示了“未对齐的 1 个连续向量在 LLM 词嵌入空间中就像一个无意义的陌生前缀 token”。

---

## 案例三：类别正确但描述细节错误 / 幻觉（`sample_id = 48`）

### 1. 输入信息

| 字段 | 值 |
|---|---|
| `sample_id` / `subject_id` | `48` / `subject-4` |
| 刺激图片 ID / 集群路径 | `n03063599_858`（`$B2L_ROOT/data/raw/thought2text/images/n03063599/n03063599_858{.JPEG,_sketch.JPEG}`） |
| 真实类别 (`true_label`) | `coffee mug`（synset `n03063599`，类别 ID `5`） |
| 参考描述 (`reference`) | `'Three coffee mugs with different colored handles and the word "coffee matters" on them.'` |
| EEG 输入张量形状 | `(1, 1, 128, 440)`（`float32`，切片 `[20:460]`） |

### 2. Stage 1 与 Projector 输出

- **Stage 1 输出**：`H_eeg` 形状 `(1, 512)`；分类器预测 `pred_label = "coffee mug"`（`cls_correct = 1` ✅）。
- **Projector 输出**：Mistral `(1, 512) -> (1, 1, 4096)`；Qwen2.5 `(1, 512) -> (1, 1, 3584)`。

### 3. LLM 实际输入结构（`ALL` 变体）

```text
[system] You are a helpful assistant.
[user]   [H_mm (1 × D_llm)] coffee mug Describe this image in one sentence:
[assistant] <开始生成>
```

### 4. 同一样本的 2 LLM × 5 变体生成结果

| 模型 | 变体 | 生成文本（`prediction` 原始输出） | R1 | B1 | Phi4-Flu | Phi4-Ade | 标记 |
|---|---|---|---:|---:|---:|---:|---|
| **Mistral-7B-v0.3** | **`ALL`** | `A white coffee mug with a black and white illustration of a cat on it.` | 29.6 | 26.7 | 5 | **2** | `Exp=1 Pred=1` |
| | `NO_STAGE2` | `A white coffee mug with a black and white illustration of a cat's face on it.` | 28.6 | 25.0 | 5 | 2 | `Exp=1 Pred=1` |
| | `ONLY_EEG` | `A man is holding a large, red, and white toy truck.` | 8.0 | 6.9 | 5 | 1 | `Exp=0 Pred=0` |
| | `ONLY_OBJ` | `Describe this image in one sentence:  a white coffee mug with a black handle and the text "World's Best Dad" written on it in blue.` | 27.0 | 20.0 | 5 | 2 | `Exp=1 Leak=1` |
| | `OBJ+RAND_EMB` | `The image depicts a round, white ceramic coffee mug with a black handle and the text "World's Best Dad" written in blue script on the front.` | 26.3 | 19.2 | 5 | 1 | `Exp=1 Pred=1` |
| **Qwen2.5-7B** | **`ALL`** | `A coffee mug with the word "Indecision" written on it.` | 41.7 | 33.5 | 5 | **1** | `Exp=1 Pred=1` |
| | `NO_STAGE2` | `A coffee mug with a picture of a doctored image of a person's head on it.` | 22.2 | 18.8 | 5 | 1 | `Exp=1 Pred=1` |
| | `ONLY_EEG` | `A white and black cat with a yellow collar standing in front of a blue door.` | 13.8 | 12.5 | 5 | 1 | `Exp=0 Pred=0` |
| | `ONLY_OBJ` | `Describe this image in one sentence:\nassistant\n a cozy ceramic coffee mug with steam rising from it, sitting on a wooden surface.` | 17.1 | 13.6 | 5 | 2 | `Exp=1 Leak=1` |
| | `OBJ+RAND_EMB` | `: The image shows a cozy ceramic coffee mug with steam rising from it.` | 14.3 | 14.3 | 5 | 2 | `Exp=1 Pred=1` |

### 5. 逐项解释

- **哪些信息正确**：两个模型的 `ALL` 都准确写出了核心物体类别 **`coffee mug`**（且 Qwen2.5 甚至捕获了“杯身上有字”的常见咖啡杯模板结构，ROUGE-1 达到 `41.7`）。
- **哪些细节缺乏支持（典型高流畅度幻觉）**：
  - **数量错误**：参考图是 `"Three coffee mugs"`，所有变体均默认生成单个杯子；
  - **颜色错误**：参考图是 `"different colored handles"`，Mistral 默认生成 `"white coffee mug"`；
  - **图案/文字幻觉**：参考图杯身文字是 `"coffee matters"`，但 Mistral `ALL` 凭空编造了 `"a black and white illustration of a cat"`，Qwen2.5 `ALL` 编造了 `"the word 'Indecision'"`，`ONLY_OBJ` 编造了 `"World's Best Dad"`。
- **为什么必然出现这类能力边界**：① 128 通道非侵入式 EEG 本身信噪比与空间分辨率有限，难以编码细粒度计数、局部颜色与 OCR 文本；② Stage 1/2 对齐的 CLIP 目标本身来自去色的 **素描图（`_sketch.JPEG`）**，且压缩成单个 512 维全局向量；③ 冻结 LLM 具备极强的语言先验，被指令要求“用一句话描述图片”时，会自动用高频合理细节填补空白，造成 **Fluency 始终接近 5.0、而 Adequacy 在分类正确样本上也仅约 1.8–2.0** 的系统性特征。

---

## 三条样本汇总对照

| 维度 | 案例一（`#476` 正确生成） | 案例二（`#5` 分类错误） | 案例三（`#48` 类别对细节错） |
|---|---|---|---|
| 真实 → 预测 | `elephant` → `elephant` ✅ | `train` → `guitar` ❌ | `coffee mug` → `coffee mug` ✅ |
| 瓶颈位置 | 无明显瓶颈（类别与典型场景契合） | **Stage 1 分类错误通过提示词直接污染 LLM** | **EEG + 素描全局向量信息带宽不足，LLM 先验幻觉** |
| 连续 EEG 向量的作用 | 主要负责风格适配与防拒答 | Mistral `ONLY_EEG` 意外召回 `train`，但被错误文本标签覆盖 | `ONLY_EEG` 完全偏离（toy truck / cat），细粒度属性不可恢复 |
| 教学结论 | 高分不等于纯 EEG 读心，需结合 5 变体对照判读 | 显式标签注入是双刃剑：对时拉高下限，错时彻底锁死语义 | 高 Fluency（5/5）会掩盖细粒度幻觉，必须联合 Adequacy 与人工检查评估 |
