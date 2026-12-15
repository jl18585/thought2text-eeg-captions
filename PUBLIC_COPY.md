# About this public copy

This repository is a public copy of the private project repository used for the course report
"Can EEG Captions Distinguish Images Within the Same Category? Reproducing Thought2Text and Comparing
Five Encoder Objectives" (ECE-GY 6123, New York University) and for the talk that went with it.

The branches `paper-table1`, `paper-table2`, `paper-table3` and `things-eeg2-retrieval` are snapshots of the
private commits that the report cites. The snapshots were cleaned before publishing; nothing else was changed.

## Left out

| What | Why |
|---|---|
| `annotation/*.html` (caption galleries and annotation pages) | The pages embed 940 pictures of the THINGS image set. `scripts/run_on_node.sh annotation_page caption_gallery` rebuilds them from a local copy of the data. |
| Example pictures under `results/exp_nvol/.../report_assets/`, the qualitative figure `report/figures/fig3_qualitative_table.*`, the report PDF that contains it, and one picture output in `notebooks/trace_one_eeg_to_caption.ipynb` (branch `things-eeg2-retrieval`) | THINGS pictures. |
| The three photographs, their sketches and the photo figure of the talk materials | ImageNet photographs and the sketches distributed with the Thought2Text data. The picture identifiers are kept in `talk/materials/*.json`. |
| Trained weights (`*.pt`) other than the four Stage 2 projectors | Not published here. The four author-protocol Stage 2 projectors are on `main` under `checkpoints/t2t/`, unchanged, with `SHA256SUMS`; the snapshot branches do not carry them. |

Picture identifiers, captions, per-trial result tables, configurations and logs are all kept.

## Rewritten strings

| In the files | Stands for |
|---|---|
| `/scratch/NETID/...`, `/home/NETID/...` | the user directory on the NYU cluster |
| `GITHUB_USER/thought2text-eeg-captions` | the address of this repository (the private repository was named `EEG_brain-to-language`) |
| `YOUR_SLURM_ACCOUNT` | the Slurm account used for the runs |
| `YOUR_DEPLOY_KEY` | the name of a key file on the cluster |

Result files that record a SHA-256 of another result file recorded it before these strings were
rewritten, so a hash of a rewritten file will not match.

## Data

The EEG recordings and pictures are not redistributed. `docs/setup_from_scratch.md` and
`docs/thought2text_reproduction.md` say where to get them: THINGS-EEG2 (Gifford et al., 2022) and the
data released with Thought2Text (Mishra et al., 2025). Two small arrays with a single trial each
(`talk/materials/sample476_arrays.npz`, and `trace_sample.npz` on the `things-eeg2-retrieval` branch)
are included because the figures are drawn from them.
