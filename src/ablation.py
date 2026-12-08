"""Feature ablation: how much of the champion's ranking is Lending Club's own pricing?

Reuses the champion pipeline from src/train.py unchanged: same out of time split, same LightGBM
settings and seed, same calibrators and selection rule, same cost assumptions, same threshold search
on out of fold calibrated 2014 scores. Only the feature list changes.

Variants
  baseline        all 25 features (the published champion)
  no_pricing      drops int_rate, grade, sub_grade_num, and installment
  no_pricing_keep_installment
                  drops int_rate, grade, sub_grade_num only. A check: installment is an exact
                  amortization of loan_amnt and int_rate on a 36 month loan, so it can leak the rate.
  pricing_only    int_rate, grade, sub_grade_num alone. A reference for how far pricing gets by itself.

Run:  python -m src.ablation
"""
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from src import config as C
from src.data import prepare, load_raw, time_split
from src import metrics as M
from src.plots import _bins
from src.train import make_lgbm

PRICING = ["int_rate", "grade", "sub_grade_num"]
PRICE_DERIVED = ["installment"]

VARIANTS = {
    "baseline": [],
    "no_pricing": PRICING + PRICE_DERIVED,
    "no_pricing_keep_installment": PRICING,
}
PRICING_ONLY = PRICING

def split_features(features):
    num = [f for f in C.NUMERIC_FEATURES if f in features]
    cat = [f for f in C.CATEGORICAL_FEATURES if f in features]
    return num, cat


def lgb_frame(df, num, cat, cats=None):
    X = df[num + cat].copy()
    cats = cats or {}
    for c in cat:
        if c not in cats:
            cats[c] = sorted(X[c].astype(str).unique())
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    for c in num:
        X[c] = X[c].astype(float)
    return X, cats


def run_variant(name, features, train, calib, test, small=False):
    """Same steps as src.train.run for the LightGBM champion, with a restricted feature list."""
    np.random.seed(C.SEED)
    num, cat = split_features(features)
    ytr, yca, yte = train[C.TARGET].values, calib[C.TARGET].values, test[C.TARGET].values
    Xtr, cats = lgb_frame(train, num, cat)
    Xca, _ = lgb_frame(calib, num, cat, cats)
    Xte, _ = lgb_frame(test, num, cat, cats)
    gbm = make_lgbm(small=small).fit(Xtr, ytr)
    pc, pt = gbm.predict_proba(Xca)[:, 1], gbm.predict_proba(Xte)[:, 1]

    oof = {m: M.cv_calibration_brier(pc, yca, m) for m in M.CALIBRATORS}
    method = min(oof, key=oof.get)
    cal = M.CALIBRATORS[method]().fit(pc, yca)
    p_test = cal.predict(pt)

    pc_oof = np.empty(len(yca))
    folds = np.random.default_rng(C.SEED).integers(0, 5, len(yca))
    for f in range(5):
        tr, te_ = folds != f, folds == f
        pc_oof[te_] = M.CALIBRATORS[method]().fit(pc[tr], yca[tr]).predict(pc[te_])
    t_star, _ = M.best_threshold(yca, pc_oof, calib["loan_amnt_raw"], C.LGD, C.GOOD_MARGIN)
    amt = test["loan_amnt_raw"].values
    chosen = M.evaluate_threshold(yte, p_test, amt, t_star, C.LGD, C.GOOD_MARGIN)
    approve_all = M.evaluate_threshold(yte, p_test, amt, 1.01, C.LGD, C.GOOD_MARGIN)
    report = M.classification_report(yte, p_test)
    approved = p_test < t_star

    # Within grade AUC, using the grade column of the test set as a stratifier only.
    gdf = pd.DataFrame({"p": p_test, "y": yte, "amount": amt, "grade": test["grade"].astype(str).values})
    sl = M.slice_report(gdf, "grade", t_star, C.LGD, C.GOOD_MARGIN, min_n=1 if small else 200)
    within = {r["grade"]: r["roc_auc"] for _, r in sl.iterrows()}
    wavg = float(np.average([r["roc_auc"] for _, r in sl.iterrows()], weights=sl["n"]))
    grade_mix = (gdf.loc[approved, "grade"].value_counts(normalize=True)
                 .reindex(list("ABCDEFG")).fillna(0.0))

    # Rank agreement with the baseline is added by the caller.
    return {
        "name": name, "n_features": len(num) + len(cat), "features": num + cat,
        "calibrator": method, "calib_year_oof_brier": oof,
        "roc_auc": report["roc_auc"], "pr_auc": report["pr_auc"], "brier": report["brier"],
        "ece": report["ece"], "mean_pred": report["mean_pred"], "observed_rate": report["observed_rate"],
        "threshold": t_star, "approval_rate": chosen["approval_rate"],
        "default_rate_approved": chosen["default_rate_approved"],
        "default_rate_declined": chosen["default_rate_declined"],
        "net_value": chosen["net_value"], "net_value_per_dollar": chosen["net_value_per_dollar"],
        "net_value_approve_all": approve_all["net_value"],
        "within_grade_auc": within, "within_grade_auc_weighted": wavg,
        "approved_grade_mix": grade_mix.to_dict(),
    }, p_test


def main(fixture=False):
    OUT_DIR = (C.REPORTS_DIR / "fixture" if fixture else C.REPORTS_DIR) / "ablation"
    src = C.PROCESSED_DIR / "loans.parquet"
    if fixture:
        df = prepare(load_raw(C.FIXTURE_PATH))
    else:
        df = pd.read_parquet(src) if src.exists() else prepare(load_raw(C.RAW_FILE))
    train, calib, test = time_split(df)
    yte = test[C.TARGET].values
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results, probs = {}, {}
    for name, drop in VARIANTS.items():
        feats = [f for f in C.FEATURES if f not in drop]
        results[name], probs[name] = run_variant(name, feats, train, calib, test, small=fixture)
        print(name, round(results[name]["roc_auc"], 4), results[name]["threshold"])
    results["pricing_only"], probs["pricing_only"] = run_variant("pricing_only", PRICING_ONLY, train, calib, test, small=fixture)

    base = probs["baseline"]
    for k, p in probs.items():
        results[k]["spearman_vs_baseline"] = float(pd.Series(p).corr(pd.Series(base), method="spearman"))

    # Approval overlap between baseline and no_pricing at their own chosen thresholds.
    a0 = base < results["baseline"]["threshold"]
    a1 = probs["no_pricing"] < results["no_pricing"]["threshold"]
    overlap = {"both_approve": float((a0 & a1).mean()), "only_baseline": float((a0 & ~a1).mean()),
               "only_ablated": float((~a0 & a1).mean()), "neither": float((~a0 & ~a1).mean())}

    # Matched approval rate: ablated model at the baseline approval rate.
    amt = test["loan_amnt_raw"].values
    t_m = float(np.quantile(probs["no_pricing"], a0.mean()))
    matched = M.evaluate_threshold(yte, probs["no_pricing"], amt, t_m, C.LGD, C.GOOD_MARGIN)

    (OUT_DIR / "ablation_metrics.json").write_text(json.dumps(
        {"results": results, "approval_overlap_baseline_vs_no_pricing": overlap,
         "no_pricing_at_baseline_approval_rate": matched,
         "dropped": {"no_pricing": PRICING + PRICE_DERIVED}}, indent=2))

    labels = {"baseline": "Champion (all 25 features)", "no_pricing": "Ablated (no grade, sub grade, rate, installment)",
              "no_pricing_keep_installment": "Check: drop grade, sub grade, rate only",
              "pricing_only": "Reference: pricing features only"}
    rows = []
    for k in ["baseline", "no_pricing", "no_pricing_keep_installment", "pricing_only"]:
        r = results[k]
        rows.append({"model": labels[k], "n_features": r["n_features"], "calibrator": r["calibrator"],
                     "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"], "brier": r["brier"], "ece": r["ece"],
                     "threshold": r["threshold"], "approval_rate": r["approval_rate"],
                     "default_rate_approved": r["default_rate_approved"],
                     "net_value": r["net_value"], "net_value_per_dollar": r["net_value_per_dollar"],
                     "within_grade_auc_weighted": r["within_grade_auc_weighted"],
                     "spearman_vs_baseline": r["spearman_vs_baseline"]})
    pd.DataFrame(rows).to_csv(OUT_DIR / "ablation_results.csv", index=False)

    g = pd.DataFrame({k: results[k]["within_grade_auc"] for k in
                      ["baseline", "no_pricing", "no_pricing_keep_installment", "pricing_only"]})
    g.index.name = "grade"
    g.to_csv(OUT_DIR / "within_grade_auc.csv")
    plot_comparison(yte, probs, results, OUT_DIR / "ablation_comparison.png")
    return results, overlap, matched


def plot_comparison(y, probs, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    style = {"baseline": ("Champion, all features", "tab:blue"), "no_pricing": ("Ablated, no pricing", "tab:red")}
    mx = max(float(np.quantile(p, 0.995)) for p in (probs["baseline"], probs["no_pricing"]))
    ax[0].plot([0, mx], [0, mx], "--", color="grey", lw=1, label="perfect")
    for k, (lab, col) in style.items():
        xs, ys = _bins(np.asarray(y), np.asarray(probs[k]))
        ax[0].plot(xs, ys, "o-", ms=4, color=col, label=f"{lab} (Brier {results[k]['brier']:.4f})")
    ax[0].set_xlabel("Predicted default probability (decile mean)")
    ax[0].set_ylabel("Observed default rate")
    ax[0].set_title("Calibration on 2015 test loans")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    grades = list("ABCDEFG")
    w = 0.38
    xs = np.arange(len(grades))
    for i, (k, (lab, col)) in enumerate(style.items()):
        vals = [results[k]["within_grade_auc"].get(g, np.nan) for g in grades]
        ax[1].bar(xs + (i - 0.5) * w, vals, w, color=col, label=lab)
    ax[1].axhline(0.5, color="grey", ls="--", lw=1)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(grades)
    ax[1].set_ylim(0.45, 0.70)
    ax[1].set_xlabel("Lending Club grade (used only to split the test set)")
    ax[1].set_ylabel("ROC AUC within grade")
    ax[1].set_title("Ranking within a grade")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    main(**vars(ap.parse_args()))
