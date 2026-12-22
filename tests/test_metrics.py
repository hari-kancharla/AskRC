"""Unit tests for the selective/calibration metrics (src/research/metrics.py)."""

import numpy as np
import pytest

from src.research.metrics import (answer_quality, calibration_metrics,
                                  false_answer_rate_at_coverage,
                                  selective_metrics)


def test_answer_quality_em_f1_perfect():
    preds = ["paris", "paris"]
    golds = [["paris"], ["paris"]]
    res = answer_quality(preds, golds)
    assert res["em"] == pytest.approx(1.0)
    assert res["f1"] == pytest.approx(1.0)
    assert res["n"] == 2


def test_answer_quality_em_f1_miss():
    res = answer_quality(["berlin"], [["paris"]])
    assert res["em"] == 0.0
    assert res["n"] == 1


def test_calibration_perfect_is_ideal():
    conf = np.array([1.0, 1.0, 0.0, 0.0])
    corr = np.array([1.0, 1.0, 0.0, 0.0])
    cal = calibration_metrics(conf, corr, n_bins=5)
    assert cal["brier"] == pytest.approx(0.0, abs=1e-6)
    assert cal["ece"] == pytest.approx(0.0, abs=1e-6)
    assert cal["mce"] == pytest.approx(0.0, abs=1e-6)


def test_calibration_worst_is_bad():
    conf = np.array([0.1, 0.2, 0.3, 0.4])
    corr = np.array([1.0, 1.0, 0.0, 0.0])
    cal = calibration_metrics(conf, corr, n_bins=4)
    assert cal["brier"] > 0.1
    assert cal["ece"] > 0.1


def test_selective_metrics_threshold_free():
    # Perfect ranking: confidence high iff correct.
    conf = np.array([0.9, 0.8, 0.2, 0.1])
    corr = np.array([1.0, 1.0, 0.0, 0.0])
    sel = selective_metrics(conf, corr, thresholds=np.array([0.5]))
    # At threshold 0.5, the two confident are answered and both correct.
    assert sel["coverage"][0] == pytest.approx(0.5)
    assert sel["selective_accuracy"][0] == pytest.approx(1.0)
    # AURC should be 0 (risk 0 wherever coverage > 0).
    assert sel["aurc"] < 1e-9


def test_selective_metrics_aurc_increases_with_noise():
    conf = np.array([0.9, 0.1, 0.1, 0.1])
    corr = np.array([1.0, 0.0, 0.0, 0.0])
    sel = selective_metrics(conf, corr, thresholds=np.linspace(0, 1, 11))
    # Noise makes risk non-zero somewhere.
    assert sel["aurc"] > 0.0


def test_false_answer_rate_at_coverage():
    conf = np.array([0.9, 0.8, 0.3, 0.2])
    corr = np.array([1.0, 1.0, 0.0, 0.0])
    out = false_answer_rate_at_coverage(conf, corr, target_coverage=0.5)
    # top-2 by confidence are the correct ones
    assert out["coverage"] == pytest.approx(0.5)
    assert out["false_answer_rate"] == pytest.approx(0.0)


def test_bootstrap_ci_bounds():
    from src.research.metrics import bootstrap_ci
    a = [0.4, 0.5, 0.6]
    b = [0.5, 0.6, 0.7]
    ci = bootstrap_ci(a, b, lambda x, y: float(np.mean(x) - np.mean(y)),
                       n_bootstrap=200, alpha=0.05, seed=0)
    assert ci["point"] < 0
    assert ci["ci_lo"] < ci["point"] < ci["ci_hi"]
