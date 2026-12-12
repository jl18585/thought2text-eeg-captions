# Talk materials

Code and exported data behind the course talk "Can EEG Captions Distinguish Images Within the Same
Category?". The notebook is the code supplement; the deck is built from what the notebook exports.

| Folder | Contents |
|---|---|
| `notebook/` | `t2t_talk_materials.ipynb` (source), `t2t_talk_materials_executed.ipynb` (the run on the NYU cluster, with outputs), `build_nb.py` (writes the source notebook), `run_talk.sh` (runs it on a node that has the data) |
| `materials/` | What the executed notebook exported: per-trial tables, the selected examples, figures, and the arrays of one test trial |
| `deck/` | Scripts that build the 17-slide deck (`.pptx`) with speaker notes |

## Notebook

Cells marked **[REPO]** read committed result files through `git show` and run anywhere this repository is
cloned. Cells marked **[HPC]** also need the Thought2Text data and the Stage 1 checkpoints under `$B2L_ROOT`;
without them they print what is missing and are skipped.

```bash
cd talk/notebook
jupyter nbconvert --to notebook --execute --output out.ipynb t2t_talk_materials.ipynb   # [REPO] cells only
bash run_talk.sh setup run                                                              # with data, on the cluster
```

The executed notebook was run against the private commit `2045658`, which is branch `paper-table3` here.
Its output showing the two mug photographs was removed (see `PUBLIC_COPY.md` at the repository root).

Examples used in the talk:

- one test trial of the reproduction: `sample_id` 476, participant 1, picture `n02504458_2716` (elephant);
- one same-class pair from the five-objective validation set: participant 4, pictures `n03063599_4204`
  and `n03063599_550` (coffee mug), classified correctly by all five groups.

## Deck

```bash
cd talk/deck
npm install                              # pptxgenjs, jszip
pip install pillow matplotlib numpy
T2T_REPO_URL=github.com/<user>/thought2text-eeg-captions ./make.sh
```

`make.sh` draws the slide-sized Stage 1 figures from `materials/sample476_arrays.npz`, builds the slides,
and turns the result chart into a dot-and-whisker chart with the 95% intervals of Table II.
The slots for the photographs and sketches (slides 5 and 14) show a labelled frame unless
`materials/images/` holds the files; the notebook writes them when it runs with the data.

Numbers on the slides come from the report and from `materials/`; the mug drawings on the first and last
main slides are illustrations and are labelled as such.
