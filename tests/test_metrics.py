import numpy as np
import pytest

from src import metrics as M


def test_theoretical_threshold():
    assert M.theoretical_threshold(0.6, 0.1) == pytest.approx(0.1 / 0.7)


def test_loan_value():
    v = M.loan_value([0, 1], [1000, 1000], lgd=0.6, margin=0.1)
    assert v.tolist() == [100.0, -600.0]


def test_evaluate_threshold_hand_computed():
    y = [0, 0, 1, 1]
    p = [0.05, 0.30, 0.10, 0.50]
    amt = [1000, 1000, 1000, 1000]
    r = M.evaluate_threshold(y, p, amt, t=0.2, lgd=0.6, margin=0.1)
    # approves loans 0 and 2: +100 and -600
    assert r["approval_rate"] == 0.5
    assert r["default_rate_approved"] == 0.5
    assert r["net_value"] == pytest.approx(-500)
    assert r["expected_cost"] == pytest.approx(500)
    assert r["net_value_per_dollar"] == pytest.approx(-0.25)


def test_best_threshold_recovers_break_even_on_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.5, 200_000)
    y = (rng.random(p.size) < p).astype(int)
    t, _ = M.best_threshold(y, p, np.ones_like(p), 0.6, 0.1)
    assert abs(t - M.theoretical_threshold(0.6, 0.1)) <= 0.02


def test_ece_zero_for_perfect_and_positive_for_biased():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 100_000)
    y = (rng.random(p.size) < p).astype(int)
    assert M.expected_calibration_error(y, p) < 0.01
    assert M.expected_calibration_error(y, np.clip(p + 0.2, 0, 1)) > 0.1


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrators_fix_shifted_scores(method):
    rng = np.random.default_rng(2)
    true = rng.uniform(0.01, 0.6, 50_000)
    y = (rng.random(true.size) < true).astype(int)
    shifted = np.clip(true * 0.5, 1e-4, 1)
    cal = M.CALIBRATORS[method]().fit(shifted, y)
    assert M.expected_calibration_error(y, cal.predict(shifted)) < M.expected_calibration_error(y, shifted)


def test_classification_report_keys():
    r = M.classification_report([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.7])
    assert r["roc_auc"] == 1.0 and set(r) >= {"pr_auc", "brier", "ece"}
