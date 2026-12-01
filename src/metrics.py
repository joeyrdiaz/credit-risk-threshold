"""Metric code: discrimination, calibration, and cost sensitive thresholds."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def expected_calibration_error(y, p, n_bins=10):
    """Weighted mean absolute gap between predicted and observed rate over quantile bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def classification_report(y, p):
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "mean_pred": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def theoretical_threshold(lgd, margin):
    """Approve when p < margin / (lgd + margin): expected value of approving is positive."""
    return margin / (lgd + margin)


def loan_value(y, amount, lgd, margin):
    """Realized value of approving each loan under the stated assumptions."""
    y, amount = np.asarray(y, float), np.asarray(amount, float)
    return amount * ((1 - y) * margin - y * lgd)


def evaluate_threshold(y, p, amount, t, lgd, margin):
    y, p, amount = map(lambda a: np.asarray(a, float), (y, p, amount))
    approve = p < t
    v = loan_value(y, amount, lgd, margin)
    n = len(y)
    originated = amount[approve].sum()
    net = v[approve].sum()
    return {
        "threshold": float(t),
        "approval_rate": float(approve.mean()) if n else 0.0,
        "default_rate_approved": float(y[approve].mean()) if approve.any() else 0.0,
        "default_rate_declined": float(y[~approve].mean()) if (~approve).any() else 0.0,
        "net_value": float(net),
        "expected_cost": float(-net),
        "net_value_per_dollar": float(net / originated) if originated else 0.0,
        "net_value_per_applicant": float(net / n) if n else 0.0,
    }


def threshold_sweep(y, p, amount, lgd, margin, thresholds=None):
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 0.61, 0.005), 3)
    rows = [evaluate_threshold(y, p, amount, t, lgd, margin) for t in thresholds]
    return pd.DataFrame(rows)


def best_threshold(y, p, amount, lgd, margin, thresholds=None):
    sweep = threshold_sweep(y, p, amount, lgd, margin, thresholds)
    return float(sweep.loc[sweep["net_value"].idxmax(), "threshold"]), sweep


class PlattCalibrator:
    def fit(self, p, y):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
        return self

    def predict(self, p):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1]


class IsotonicCalibrator:
    def fit(self, p, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def predict(self, p):
        return self.iso.predict(p)


CALIBRATORS = {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}


def cv_calibration_brier(p, y, method, k=5, seed=42):
    """Out of fold Brier for a calibrator fitted within the calibration set."""
    p, y = np.asarray(p), np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, k, len(p))
    out = np.empty(len(p))
    for f in range(k):
        tr, te = folds != f, folds == f
        out[te] = CALIBRATORS[method]().fit(p[tr], y[tr]).predict(p[te])
    return float(brier_score_loss(y, out))


def slice_report(df, by, t, lgd, margin, p_col="p", y_col="y", amt_col="amount", min_n=200):
    rows = []
    for key, g in df.groupby(by, observed=True):
        if len(g) < min_n:
            continue
        r = evaluate_threshold(g[y_col], g[p_col], g[amt_col], t, lgd, margin)
        auc = float(roc_auc_score(g[y_col], g[p_col])) if g[y_col].nunique() == 2 else None
        rows.append({
            by: str(key), "n": int(len(g)), "default_rate": float(g[y_col].mean()),
            "mean_pred": float(g[p_col].mean()),
            "calibration_gap": float(g[p_col].mean() - g[y_col].mean()),
            "roc_auc": auc, "approval_rate": r["approval_rate"],
            "default_rate_approved": r["default_rate_approved"],
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
