import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.caption_utils import (needs_shorter, pick_shorter, caption_prompt, caption_stats, clean_concept, concept_derangement,  # noqa: E402
                               fix_leading_article, mentions_concept, postprocess_caption, split_at_placeholder, template_caption,
                               unigram_f1, with_article)
from b2l.data.captions import CAPTION_COLUMNS, caption_paths, load_captions_checked  # noqa: E402


def test_concept_names():
    assert clean_concept("air_conditioner") == "air conditioner"
    assert clean_concept("bat2") == "bat"
    assert with_article("apple") == "an apple" and with_article("drum") == "a drum"
    assert with_article("jeans") == "jeans" and with_article("glass") == "a glass" and with_article("bus") == "a bus"
    assert template_caption("ice_cube") == "A photo of an ice cube."
    assert "aircraft carrier" in caption_prompt("aircraft_carrier") and "{" not in caption_prompt("x")
    simple = caption_prompt("aircraft_carrier", "simple")
    assert "aircraft carrier" in simple and "{" not in simple and simple != caption_prompt("aircraft_carrier")
    with pytest.raises(ValueError):
        caption_prompt("x", "nope")


def test_postprocess_caption():
    assert postprocess_caption('  "A red apple on a table"\n\nMore text') == "A red apple on a table."
    assert postprocess_caption("A  dog   runs!") == "A dog runs!"
    assert postprocess_caption("\n \n") == ""


def test_mentions_and_f1():
    assert mentions_concept("Two brown bats hang from a branch.", "bat1")
    assert mentions_concept("A white air conditioner on a wall.", "air_conditioner")
    assert mentions_concept("A conditioner for air, white.", "air_conditioner")          # all words present
    assert not mentions_concept("A white box on a wall.", "air_conditioner")
    assert not mentions_concept("An elegant black leather belt.", "leg")                 # whole words only
    assert not mentions_concept("A toyota parked outside.", "toy") and not mentions_concept("A carpet.", "car")
    assert mentions_concept("Several ripe cherries in a bowl.", "cherry") and mentions_concept("Green leaves.", "leaf")
    assert mentions_concept("Two glass boxes.", "box") and mentions_concept("A sharp knife.", "knives")
    assert mentions_concept("A brass door knob.", "doorknob") and mentions_concept("A brass doorknob.", "door_knob")
    assert mentions_concept("A gray T-shirt on a hanger.", "t-shirt") and not mentions_concept("", "cat")
    assert unigram_f1("a red apple", "a red apple") == pytest.approx(1.0)
    assert unigram_f1("a red apple", "A red apple on a table.") == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert unigram_f1("green car", "a red apple") == 0.0
    st = caption_stats(["A red apple.", "A red apple.", "A dog."], ["apple", "apple", "cat"])
    assert st["n_distinct"] == 2 and st["object_rate"] == pytest.approx(2 / 3) and st["n_empty"] == 0


def test_concept_derangement():
    concepts = [f"c{i // 3}" for i in range(60)]
    perm, bad = concept_derangement(concepts, seed=3)
    assert bad == 0 and sorted(perm.tolist()) == list(range(60))
    assert all(concepts[perm[i]] != concepts[i] for i in range(60))
    perm2, _ = concept_derangement(concepts, seed=3)
    assert (perm == perm2).all()                                                    # fixed by the seed


def test_split_at_placeholder():
    assert split_at_placeholder("<s>user\n<<EEG>>Describe.</s>", "<<EEG>>") == ("<s>user\n", "Describe.</s>")
    with pytest.raises(ValueError):
        split_at_placeholder("no placeholder", "<<EEG>>")
    with pytest.raises(ValueError):
        split_at_placeholder("<<EEG>> twice <<EEG>>", "<<EEG>>")


def test_caption_loader_checks_order(tmp_path):
    man = pd.DataFrame({"cond_idx": [0, 1, 2], "img_relpath": ["a/1.jpg", "a/2.jpg", "b/1.jpg"],
                        "concept_name": ["a", "a", "b"]})
    cfg = {"paths": {"captions_dir": str(tmp_path)}, "captions": {"name": "t"}}
    with pytest.raises(FileNotFoundError):
        load_captions_checked(cfg, "train", man)
    df = pd.DataFrame({"cond_idx": [0, 1, 2], "img_relpath": man["img_relpath"], "concept": man["concept_name"],
                       "caption": ["An a.", "Another a.", "A b."], "source": "vlm", "mentions_concept": 1})[CAPTION_COLUMNS]
    df.to_csv(caption_paths(tmp_path, "t", "train"), index=False)
    assert load_captions_checked(cfg, "train", man) == ["An a.", "Another a.", "A b."]
    df.iloc[[1, 0, 2]].assign(cond_idx=[0, 1, 2]).to_csv(caption_paths(tmp_path, "t", "train"), index=False)
    with pytest.raises(ValueError, match="order differs"):
        load_captions_checked(cfg, "train", man)
    df.assign(caption=["An a.", " ", "A b."]).to_csv(caption_paths(tmp_path, "t", "train"), index=False)
    with pytest.raises(ValueError, match="empty"):
        load_captions_checked(cfg, "train", man)
    df.iloc[:2].to_csv(caption_paths(tmp_path, "t", "train"), index=False)
    with pytest.raises(ValueError):
        load_captions_checked(cfg, "train", man)
    assert np.isfinite(1.0)


def test_fix_leading_article():
    f = fix_leading_article
    assert f("An fluffy white cloud against a blue sky.") == "A fluffy white cloud against a blue sky."
    assert f("A orange cat on a sofa.") == "An orange cat on a sofa."
    assert f("An old, worn boot.") == "An old, worn boot." and f("A red apple.") == "A red apple."
    assert f("An ukulele on a stand.") == "A ukulele on a stand." and f("A uniform on a hanger.") == "A uniform on a hanger."
    assert f("An umbrella in the rain.") == "An umbrella in the rain." and f("A hourglass with sand.") == "An hourglass with sand."
    assert f("An MRI machine in a room.") == "An MRI machine in a room."            # acronym left alone
    assert f("Several red apples.") == "Several red apples." and f("An") == "An"
    assert f("A 3-wheeled cart.") == "A 3-wheeled cart."


def test_stage6_rescore_and_paired_stats(tmp_path):
    import json

    from b2l.adapter_report import paired_stats, paired_stats_markdown, rebuild_report

    rng = np.random.default_rng(0)
    n = 40
    names = ["apple", "drum", "cat", "kite", "lamp", "sofa", "tent", "wolf"]
    concepts = [names[i % 8] for i in range(n)]
    summ = {"route": "", "best_step": 5, "train": {"steps_run": 5, "stop_reason": "max_epochs"},
            "validation_best": {"loss": 2.0, "loss_shuffled_eeg": 2.5, "loss_mean_vector": 2.2, "gap_shuffled": 0.5,
                                "tok_acc": 0.5, "frac_samples_real_better_than_shuffled": 0.9},
            "generation_best": {}}
    ad = {"tag": "t", "subject": "sub-01", "baseline_no_eeg_prompt": {"loss": 6.0}, "adapters": {}}
    for route, shift in (("contrastive", 0.5), ("mse", 0.1)):
        d = tmp_path / route
        d.mkdir()
        real = rng.uniform(1.5, 2.5, n)
        pd.DataFrame({"cond_idx": range(n), "concept": concepts, "reference": [f"A red {c}." for c in concepts],
                      "generated": [f"A red {c}." if i < 10 else "An elegant vase." for i, c in enumerate(concepts)],
                      "generated_shuffled": ["An elegant vase."] * n, "n_tok": 6, "nll_per_tok": real,
                      "nll_per_tok_shuffled": real + shift, "nll_per_tok_meanvec": real + 0.05,
                      "object_hit": 0, "object_hit_shuffled": 0, "f1": 0.0, "f1_shuffled": 0.0}).to_csv(d / "val_captions.csv", index=False)
        (d / "summary.json").write_text(json.dumps({**summ, "route": route}))
        ad["adapters"][route] = {"name": route}
    (tmp_path / "adapters.json").write_text(json.dumps(ad))
    md = rebuild_report(tmp_path)
    assert "| 10 / 0 of 40 |" in md                                          # object hits recomputed from the captions
    s = json.loads((tmp_path / "contrastive" / "summary.json").read_text())
    assert s["generation_best"]["real"]["object_rate"] == pytest.approx(0.25) and "rescored" in s
    st = paired_stats(tmp_path, n_boot=500, seed=1)
    a, b = st["routes"]["contrastive"], st["routes"]["mse"]
    assert a["gap_shuffled"]["value"] == pytest.approx(0.5) and b["gap_shuffled"]["value"] == pytest.approx(0.1)
    assert a["gap_shuffled"]["ci95"][0] == pytest.approx(0.5) and a["object_named"] == {"real": 10, "shuffled": 0, "n": 40}
    p = st["pairs"]["contrastive_minus_mse"]
    assert p["gap_shuffled"]["value"] == pytest.approx(0.4) and p["val_loss"]["ci95"][0] < p["val_loss"]["ci95"][1]
    assert "contrastive − mse" in paired_stats_markdown(st)


def test_short_caption_retry_rule():
    assert needs_shorter("A bowl of pesto sits next to a block of cheese on a table.", 10)
    assert needs_shorter("A sundae in a glass, next to cookies.", 10) and not needs_shorter("A glass ashtray on the table.", 10)
    assert pick_shorter("A sundae in a glass, next to cookies.", "A sundae in a glass.") == "A sundae in a glass."
    assert pick_shorter("A sundae in a glass.", "A chocolate sundae in a tall glass.") == "A sundae in a glass."
    assert pick_shorter("A sundae in a glass.", "Sundae.") == "A sundae in a glass."
    assert "{" not in caption_prompt("ice_cube", "simple_retry") and "ice cube" in caption_prompt("ice_cube", "simple_retry")
