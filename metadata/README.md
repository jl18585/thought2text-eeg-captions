阶段①在服务器上生成的对应表与核对报告会复制到 `metadata/<subject>/`，请提交进 git：

- `manifest_train.csv` / `manifest_test.csv`：EEG 条件 → 图片 → CLIP 特征行号
- `stage1_audit.md`：核对报告

图片描述（caption）请以 `img_relpath` 为键，这样和 EEG、CLIP 特征用的是同一张表。
