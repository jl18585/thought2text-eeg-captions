# Thought2Text Stage-2 projector checkpoints (author protocol, tag t2t_v1)

Image-primed projector (CLIP ViT-B/32 sketch embedding to one soft token) from Stage 2 of the
`author` protocol run of 2026-11-27, seed 42. One pair per LLM:

- `t2t_v1/Mistral-7B-Instruct-v0.3/author/stage2_shared/projector_{last,best}.pt`
- `t2t_v1/Qwen2.5-7B-Instruct/author/stage2_shared/projector_{last,best}.pt`

`projector_last.pt` is the file the author protocol selects (`select_checkpoint: last`), i.e. the one
Stage 3 starts from; `projector_best.pt` is the epoch with the lowest validation loss.
Llama-3-8B was not run, so it has no projector.

Copied unchanged from `$B2L_ROOT/checkpoints/t2t/` on the NYU cluster. `SHA256SUMS` lists the hashes:
`cd checkpoints/t2t && sha256sum -c SHA256SUMS`. The copies under `t2t_v1_picsplit/` on the cluster are
byte-identical and are not repeated here. To reuse, copy `t2t_v1/` into `$B2L_ROOT/checkpoints/t2t/`.

`/checkpoints/` and `*.pt` are git-ignored; these four files were added with `git add -f`.

> Public copy: the four `.pt` files are not included here. `SHA256SUMS` still lists their hashes.
