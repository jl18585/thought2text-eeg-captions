import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.training_utils import EarlyStopper, lr_factor, metric_mode  # noqa: E402


def test_metric_mode():
    assert metric_mode("val_top5") == "max"
    assert metric_mode("val_mrr") == "max"
    assert metric_mode("val_loss") == "min"
    assert metric_mode("val_mse") == "min"
    assert metric_mode("val_contrastive") == "min"
    assert metric_mode("val_median_rank") == "min"
    assert metric_mode("val_loss", "max") == "max"
    with pytest.raises(ValueError):
        metric_mode("val_top5", "up")


def test_lr_schedule_warmup_then_cosine():
    total, warm = 40 * 123, 2 * 123
    f = [lr_factor(s, total, warm, 0.01, "cosine") for s in range(total)]
    assert f[0] == pytest.approx(1 / warm)
    assert f[warm - 1] == pytest.approx(1.0)
    assert f[warm] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(f[:warm], f[1:warm]))          # rises during warm-up
    assert all(a >= b - 1e-12 for a, b in zip(f[warm:], f[warm + 1:]))       # then never increases
    mid = warm + (total - warm) // 2
    assert f[mid] == pytest.approx(0.01 + 0.99 * 0.5, abs=1e-3)
    assert 0.01 <= f[-1] < 0.011
    assert lr_factor(total + 5, total, warm, 0.01, "cosine") == pytest.approx(0.01)
    assert lr_factor(500, total, warm, 0.01, "constant") == 1.0
    assert lr_factor(0, total, 0, 0.0, "cosine") == 1.0


def test_early_stopper_max_mode():
    es = EarlyStopper("max", patience=3, min_epochs=5)
    seq = [0.10, 0.12, 0.11, 0.11, 0.115, 0.11, 0.13, 0.12, 0.12, 0.12]
    out = [es.update(i + 1, v) for i, v in enumerate(seq)]
    assert [imp for imp, _ in out] == [True, True, False, False, False, False, True, False, False, False]
    # 3 bad epochs after epoch 2 are reached at epoch 5 (= min_epochs) -> stop there
    assert [stop for _, stop in out][:5] == [False, False, False, False, True]
    assert es.best_epoch == 7 and es.best_value == pytest.approx(0.13)


def test_early_stopper_min_mode_and_min_epochs():
    es = EarlyStopper("min", patience=2, min_epochs=6, min_delta=0.01)
    seq = [1.0, 0.9, 0.895, 0.894, 0.893, 0.892]          # gains smaller than min_delta do not count
    stops = [es.update(i + 1, v)[1] for i, v in enumerate(seq)]
    assert stops == [False, False, False, False, False, True]
    assert es.best_epoch == 2 and es.best_value == pytest.approx(0.9)


def test_early_stopper_disabled_and_nan():
    es = EarlyStopper("max", patience=0)
    assert es.update(1, float("nan")) == (True, False)     # keeps one checkpoint
    assert es.best_value is None
    assert es.update(2, 0.2) == (True, False)              # a real value replaces it
    assert all(not es.update(e, 0.1)[1] for e in range(3, 30))
    assert es.best_epoch == 2 and not math.isnan(es.best_value)


def _fake_summary(route, lr, top5, mrr, tag="t1"):
    m = {"val_top1": top5 / 4, "val_top5": top5, "val_mrr": mrr, "val_median_rank": 100.0, "val_cos": 0.1,
         "trsub_top5": top5 * 2}
    return {"name": f"{route}_lr{lr}", "tag": tag, "route": route, "lr": lr, "select_by": "val_top5",
            "select_mode": "max", "best_value": top5, "best_epoch": 7, "epochs_run": 17, "stop_reason": "early_stop",
            "best_metrics": m, "train_time_s": 60.0, "checkpoint_best": f"/x/{route}_lr{lr}/best.pt",
            "baselines": {"chance_val_top1": 1 / 740, "chance_val_mrr": 0.0097, "chance_val_median_rank": 370.5,
                          "mean_predictor_val_cos": 0.7, "mean_predictor_val_mse": 0.0007}}


def test_stage4_select_picks_best_per_route(tmp_path):
    res = tmp_path / "results/stage4/sub-01"
    runs = [_fake_summary("contrastive", 1e-4, 0.10, 0.05), _fake_summary("contrastive", 5e-4, 0.15, 0.07),
            _fake_summary("mse", 1e-4, 0.03, 0.02), _fake_summary("mse", 2e-4, 0.03, 0.025),   # tie -> higher MRR
            _fake_summary("mse", 1e-3, 0.50, 0.5, tag="other")]                                # other tag: ignored
    for s in runs:
        d = res / s["name"]
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(s))
    env = {"B2L_ROOT": str(tmp_path), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(REPO / "scripts/stage4_select.py"), "--tag", "t1"],
                       cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    sel = json.loads((res / "selected_t1.json").read_text())
    assert sel["selected"]["contrastive"]["name"] == "contrastive_lr0.0005"
    assert sel["selected"]["mse"]["name"] == "mse_lr0.0002"
    assert sel["selected"]["mse"]["n_candidates"] == 2
    assert "★" in (res / "sweep_t1.md").read_text()
