固定的训练/验证划分（原 THINGS-EEG2 训练部分 16540 个条件 → 15800 训练 + 740 验证，seed 2023）。
下标是 `manifest_train.csv` 的 `cond_idx`。测试集 200 个条件不在这里。

- `train_val_seed2023_condition.json`：按条件随机划分（默认，与中期报告一致）
- `train_val_seed2023_concept.json`：按概念划分（74 个概念 × 10 张）

不要手工修改；`tests/test_stage1_2.py` 会检查文件与代码生成的结果一致。
