import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from b2l.config import load_config  # noqa: E402
from b2l.data.manifest import build_manifest  # noqa: E402
from b2l.data.preprocess import average_repetitions, make_split, validate_split  # noqa: E402
from b2l.utils import load_json  # noqa: E402


def test_average_repetitions_shape_and_values():
    x = np.random.default_rng(0).standard_normal((5, 4, 63, 250)).astype(np.float32)
    a = average_repetitions(x, (0, 250), chunk=2)
    assert a.shape == (5, 1, 63, 250) and a.dtype == np.float32
    np.testing.assert_allclose(a[:, 0], x.mean(axis=1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", ["condition", "concept"])
def test_split_deterministic_and_disjoint(mode):
    cid = np.arange(16540) // 10 + 1
    s1, s2 = make_split(16540, 740, 2023, mode, cid), make_split(16540, 740, 2023, mode, cid)
    assert s1["val_idx"] == s2["val_idx"]
    assert (s1["n_train"], s1["n_val"]) == (15800, 740)
    assert not validate_split(s1, 16540, 740)
    if mode == "concept":
        assert len(set(cid[s1["val_idx"]])) == 74
        assert not set(cid[s1["val_idx"]]) & set(cid[s1["train_idx"]])


@pytest.mark.parametrize("mode", ["condition", "concept"])
def test_committed_split_files_match_code(mode):
    s = load_json(REPO / f"splits/train_val_seed2023_{mode}.json")
    ref = make_split(16540, 740, 2023, mode, np.arange(16540) // 10 + 1)
    assert s["val_idx"] == ref["val_idx"] and s["val_hash"] == ref["val_hash"]


def test_manifest_on_fake_tree(tmp_path, monkeypatch):
    import smoke_test

    smoke_test.make_fake_tree(tmp_path)
    monkeypatch.setenv("B2L_ROOT", str(tmp_path))
    cfg = load_config("configs/data.yaml", ["expected.n_train=40", "expected.n_test=4",
                                            "expected.n_train_concepts=4", "expected.n_test_concepts=4"])
    df_tr, df_te, audit = build_manifest(cfg, skip_hash=True)
    assert audit.ok, [c for c in audit.checks if c["status"] == "FAIL"]
    assert len(df_tr) == 40 and len(df_te) == 4
    assert (df_tr["feature_row"] == df_tr["cond_idx"]).all()
    assert df_tr.loc[10, "img_relpath"].startswith("training_images/00002_thing2/")


def test_manifest_detects_bad_metadata_order(tmp_path, monkeypatch):
    import smoke_test

    smoke_test.make_fake_tree(tmp_path)
    p = tmp_path / "data/raw/things-eeg2/image_metadata.npy"
    md = np.load(p, allow_pickle=True).item()
    md["train_img_files"][0], md["train_img_files"][1] = md["train_img_files"][1], md["train_img_files"][0]
    np.save(p, md, allow_pickle=True)
    monkeypatch.setenv("B2L_ROOT", str(tmp_path))
    cfg = load_config("configs/data.yaml", ["expected.n_train=40", "expected.n_test=4",
                                            "expected.n_train_concepts=4", "expected.n_test_concepts=4"])
    _, _, audit = build_manifest(cfg, skip_hash=True)
    assert not audit.ok


def test_manifest_accepts_cropped_baseline_times(tmp_path, monkeypatch):
    """Real sub-01 files: `times` has 300 points (-0.2..0.996 s) while the data has 250 samples."""
    import smoke_test

    smoke_test.make_fake_tree(tmp_path)
    eeg = tmp_path / "data/raw/things-eeg2/Preprocessed_data_250Hz/sub-01"
    for name in ("preprocessed_eeg_training.npy", "preprocessed_eeg_test.npy"):
        d = np.load(eeg / name, allow_pickle=True).item()
        d["times"] = np.arange(-50, 250) / 250.0
        np.save(eeg / name, d, allow_pickle=True)
    monkeypatch.setenv("B2L_ROOT", str(tmp_path))
    cfg = load_config("configs/data.yaml", ["expected.n_train=40", "expected.n_test=4",
                                            "expected.n_train_concepts=4", "expected.n_test_concepts=4"])
    _, _, audit = build_manifest(cfg, skip_hash=True)
    assert audit.ok
    warn = [c for c in audit.checks if c["status"] == "WARN" and "times length" in c["check"]]
    assert len(warn) == 2 and "0.000..0.996" in warn[0]["detail"]
