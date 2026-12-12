# 带图片的页面

| 文件 | 内容 |
|---|---|
| `captions_test.html`、`captions_val.html` | 图片与参考描述对照（测试集 200 张、验证集 740 张），可搜索，可切换“网格 / 左图右文” |
| `captions_test_simple.html`、`captions_val_simple.html` | 同上，用的是第二套简短描述；勾选“同时显示原来的长描述”可以对比两套 |
| `annotate_test.html`、`annotate_val.html` | 属性 / 关系探查用的人工标注页面，用法见 [`docs/probe_annotation.md`](../docs/probe_annotation.md) |

在 GitHub 上点开文件后用右上角的下载按钮（Download raw file）下载，再用 Chrome 打开；直接在 GitHub 里看只会显示源代码。

**这些文件里嵌有 THINGS 数据集的图片，只在仓库为私有时才放在这里；把仓库改回公开之前要先把它们删掉（包括 git 历史）。**

重新生成并复制到这个目录：服务器上 `bash scripts/run_on_node.sh annotation_page caption_gallery publish_pages`，然后提交。
简短描述的两页：命令前面加 `B2L_CAP_NAME=qwen25vl7b_simple`。
