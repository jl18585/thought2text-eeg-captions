# 用冻结的 Stage 2 教师训练 Thought2Text 的 EEG 编码器

实验基于 `feat/t2t-repro` 的 CVPR2017 全被试干净协议。沿用原始 ChannelNet、40 类 CE、512 维 sketch CLIP 向量、线性投影器和冻结 7B。默认按验证分类准确率选择 Stage 1，另记录冻结 Stage 2 及完成 Stage 3 后的自由生成。所有训练组共享类别标签和数据划分。

| 组 | Stage 1 分类 CE 以外的监督 |
|---|---|
| A | clean MSE 原入口 |
| B | 原始坐标的 Huber |
| C | 图片教师到 EEG 学生的逐 token KL |
| D | Huber + 逐 token KL |
| E | Huber + 同一冻结 decoder 对真实答案的逐 token CE |
| F | Huber 对正确图片，KL 对同类别另一张图。每个训练类需要至少两张不同图片，D/F 保持共同样本。 |

每个答案位置用相同的参考前缀。KL 方向为 image → EEG，温度修正为 T²，分母为有效 caption/EOS token 数。图像教师与学生使用同一份冻结 LLM/projector。教师无梯度，学生分块精算对 EEG embedding 的梯度，再经过完整 batch 的 ChannelNet 一次反传，保留批归一化统计和分类损失。解码器的教师强制前向右填充以保持不同 microbatch 下相同的有效 token 位置。验证日志中的 val_loss 沿用原 CE+MSE 诊断，train_loss 使用各组实际目标。

## NYU GPU 会话

从仓库根目录激活现有环境。先运行一次 MSE 基线和图像教师，再仅在验证集检验教师。prepare 的 Stage 2 只用训练图像拟合、验证选模，并在进入 Stage 3 前返回。教师训练固定 seed 42，同一图像教师配置供各 EEG seed 共用。首轮用小试验确认 GPU 显存与墙钟时间。

```bash
source configs/env.sh && b2l_activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m b2l.t2t.kd_experiment prepare
python -m b2l.t2t.kd_experiment probe --limit 40
```

probe 固定类别和前缀，用验证集内同类的另一张图替换视觉向量，按 image_id 去重；保存两路自由生成描述、每个答案 token 的真实词 log p 和差值均值。可用下方评分器计算配对图区间，逐词核查动作等内容词。如果教师的视觉条件几乎不改变实例细节，应先诊断教师再扩大训练。

```bash
for group in A B C D E; do
  python -m b2l.t2t.kd_experiment train --group "$group" --seed 42 || break
  python -m b2l.t2t.kd_experiment controls --phase stage2 --group "$group" --limit 40 || break
  python -m b2l.t2t.kd_experiment adapt --group "$group" || break
  python -m b2l.t2t.kd_experiment controls --phase stage3 --group "$group" --limit 40 || break
done
```

默认正参数为 `--temperature 1 --delta 0.5 --reg-weight 0.5 --token-weight 0.5 --microbatch 1`。它们是起始值，实际超参仅用训练与验证数据确定。若使用 `--stage1-set train.epochs=2` 做短跑，需在 prepare、train、adapt、controls 和 infer 中都传相同参数。初始试跑后的正式比较固定同等完整预算，可逐一使用 seed 42、43、44，每个新 seed 先 prepare 以获得固定标签用的对应 A 组分类器。第二模型用 `--llm-config configs/t2t/qwen25_7b_clean.yaml`，所有步骤沿用相同配置。F 为可选机制检验。组、种子、配置、split 哈希、教师哈希进入训练身份或路径，CLI 会打印实际 tag。重启相同命令会恢复 Stage 1/3 已保存的 epoch。磁盘和 GPU 权重依赖与原项目相同，首次加载独立评分器还需要其权重。

## 留出测试与配对统计

选定超参后再运行测试。infer 走原有干净协议，生成 ALL、ONLY_EEG、ONLY_OBJ、OBJ+RAND_EMB 的结果。controls 分别在冻结 Stage 2 和适配后的 Stage 3 生成标准预测标签描述、固定 A 组预测标签描述、同被试同类不同图的错配 EEG 描述。每条保留 trial、image、foil 与 donor ID，元数据记录候选数、合格数、选中数和 checkpoint 哈希。类别内选择题的干扰图在组间固定。无合格配对的试次从该诊断排除；标准 infer 包含全部测试试次。

```bash
python -m b2l.t2t.kd_experiment infer --group D
python -m b2l.t2t.kd_experiment controls --group D --split test
```

用相同命令分别生成 A/B/E 等对照。从控制命令最后打印的文件路径中取同一 split、phase、pair-seed、训练 seed 的 JSONL，第一份为 A。训练完成后可将配对种子改为 2024、2025 做敏感性分析；F 的训练错配由训练参数 pair-seed 固定，评估换配请用独立参数 `--eval-pair-seed`。

```bash
python -m b2l.t2t.kd_score "$A_JSONL" "$D_JSONL" "$E_JSONL" --out "$B2L_ROOT/results/t2t/kd_score_seed42"
```

默认评分器为独立于训练教师的 CLIP ViT-L/14，输入为原始 RGB。可通过 --model 和 --revision 固定已缓存版本。每句分别匹配正确图和同类错图，得分为 1、0.5 或 0，先按原始刺激图平均，再做 10,000 次配对图片 bootstrap。summary.json 给出 standard_score、固定标签 matched_score、错配 swapped_score、gap 和相对第一组的差值。教师 probe 输出也可单独送入此命令。blind_review.csv 含按类别抽取的至多 100 张图、相同试次的匿名描述，供两位评分员独立核查真实细节和幻觉；blind_key.csv 保留解盲键。

原作者体系的 BLEU、ROUGE、Adequacy、拒答等指标使用原脚本。KDTAG 取 infer 命令打印的 tag。
```bash
python scripts/t2t_eval.py --llm-config configs/t2t/mistral_7b_v03_clean.yaml --subjects 0 --variants ALL,ONLY_EEG,ONLY_OBJ,OBJ+RAND_EMB --judge none --set experiment.tag="$KDTAG"
```

D−A 是最终生成的主比较；D−E 区分软分布蒸馏与提前加入真实 caption 监督。报告每个 seed 的效应、图级置信区间、固定标签且打乱 EEG 后的差值，以及盲评的正确细节和幻觉率。真实图像、EEG 和 7B 性能须在集群上实测。CPU 合成回归可用 `python -m pytest -q tests/test_t2t_kd.py tests/test_t2t.py`。
