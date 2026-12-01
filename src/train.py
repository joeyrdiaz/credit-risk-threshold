"""Train, calibrate, choose a cost sensitive threshold, and write metrics, scores, and charts."""
import argparse
import warnings
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C
from src.data import load_raw, prepare, time_split
from src.leakage import assert_no_leakage
from src import metrics as M
from src.plots import plot_calibration, plot_cost_curve

warnings.filterwarnings("ignore", message="Unknown solver options")


def make_logreg():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), C.NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), C.CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def to_lgb_frame(df, categories=None):
    X = df[C.FEATURES].copy()
    cats = categories or {}
    for c in C.CATEGORICAL_FEATURES:
        if c not in cats:
            cats[c] = sorted(X[c].astype(str).unique())
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    for c in C.NUMERIC_FEATURES:
        X[c] = X[c].astype(float)
    return X, cats


def make_lgbm(small=False):
    return lgb.LGBMClassifier(
        n_estimators=60 if small else 600, learning_rate=0.03, num_leaves=31,
        min_child_samples=20 if small else 200, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=C.SEED, verbose=-1,
    )


def run(fixture=False):
    np.random.seed(C.SEED)
    src = C.PROCESSED_DIR / ("loans_fixture.parquet" if fixture else "loans.parquet")
    if src.exists():
        df = pd.read_parquet(src)
    else:
        df = prepare(load_raw(C.FIXTURE_PATH if fixture else C.RAW_FILE))
    assert_no_leakage(C.FEATURES)
    train, calib, test = time_split(df)
    out_dir = C.REPORTS_DIR / "fixture" if fixture else C.REPORTS_DIR
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ytr, yca, yte = train[C.TARGET].values, calib[C.TARGET].values, test[C.TARGET].values
    raw = {}
    lr = make_logreg().fit(train[C.FEATURES], ytr)
    raw["logreg"] = (lr.predict_proba(calib[C.FEATURES])[:, 1], lr.predict_proba(test[C.FEATURES])[:, 1])
    Xtr, cats = to_lgb_frame(train)
    Xca, _ = to_lgb_frame(calib, cats)
    Xte, _ = to_lgb_frame(test, cats)
    gbm = make_lgbm(small=fixture).fit(Xtr, ytr)
    raw["lightgbm"] = (gbm.predict_proba(Xca)[:, 1], gbm.predict_proba(Xte)[:, 1])

    results, test_probs, calib_probs = {}, {}, {}
    for name, (pc, pt) in raw.items():
        results[name] = {"uncalibrated": M.classification_report(yte, pt),
                         "calib_set_auc": M.classification_report(yca, pc)["roc_auc"]}
        test_probs[(name, "uncalibrated")], calib_probs[(name, "uncalibrated")] = pt, pc
        for meth, cls in M.CALIBRATORS.items():
            cal = cls().fit(pc, yca)
            test_probs[(name, meth)] = cal.predict(pt)
            calib_probs[(name, meth)] = M.cv_calibration_brier(pc, yca, meth)  # out of fold Brier
            results[name][meth] = M.classification_report(yte, test_probs[(name, meth)])
            results[name][meth]["calib_set_oof_brier"] = calib_probs[(name, meth)]

    # Selection uses only the calibration year, never the test year.
    champ = max(raw, key=lambda n: results[n]["calib_set_auc"])
    method = min(M.CALIBRATORS, key=lambda m: calib_probs[(champ, m)])
    champ_cal = M.CALIBRATORS[method]().fit(raw[champ][0], yca)
    # Threshold chosen on the calibration year using out of fold calibrated scores.
    pc_oof = np.empty(len(yca))
    folds = np.random.default_rng(C.SEED).integers(0, 5, len(yca))
    for f in range(5):
        tr, te_ = folds != f, folds == f
        pc_oof[te_] = M.CALIBRATORS[method]().fit(raw[champ][0][tr], yca[tr]).predict(raw[champ][0][te_])
    t_star, _ = M.best_threshold(yca, pc_oof, calib["loan_amnt_raw"], C.LGD, C.GOOD_MARGIN)
    t_theory = M.theoretical_threshold(C.LGD, C.GOOD_MARGIN)
    p_test = champ_cal.predict(raw[champ][1])
    amt = test["loan_amnt_raw"].values

    chosen = M.evaluate_threshold(yte, p_test, amt, t_star, C.LGD, C.GOOD_MARGIN)
    approve_all = M.evaluate_threshold(yte, p_test, amt, 1.01, C.LGD, C.GOOD_MARGIN)
    grade_rule = test["grade"].isin(list("ABC")).values
    v = M.loan_value(yte, amt, C.LGD, C.GOOD_MARGIN)
    grade_baseline = {
        "rule": "approve grades A to C",
        "approval_rate": float(grade_rule.mean()),
        "default_rate_approved": float(yte[grade_rule].mean()),
        "net_value": float(v[grade_rule].sum()),
    }
    # Matched approval rate comparison against the grade rule.
    t_match = float(np.quantile(p_test, grade_rule.mean()))
    model_matched = M.evaluate_threshold(yte, p_test, amt, t_match, C.LGD, C.GOOD_MARGIN)

    sensitivity = []
    for lgd in [0.4, 0.5, 0.6, 0.7, 0.8]:
        t_l, _ = M.best_threshold(yca, pc_oof, calib["loan_amnt_raw"], lgd, C.GOOD_MARGIN)
        r = M.evaluate_threshold(yte, p_test, amt, t_l, lgd, C.GOOD_MARGIN)
        base = M.evaluate_threshold(yte, p_test, amt, 1.01, lgd, C.GOOD_MARGIN)
        sensitivity.append({"lgd": lgd, "margin": C.GOOD_MARGIN, "threshold": t_l,
                            "approval_rate": r["approval_rate"], "net_value": r["net_value"],
                            "approve_all_net_value": base["net_value"]})

    sweep_test = M.threshold_sweep(yte, p_test, amt, C.LGD, C.GOOD_MARGIN)
    scores = pd.DataFrame({"p": p_test, "y": yte, "amount": amt,
                           "grade": test["grade"].astype(str).values,
                           "purpose": test["purpose"].astype(str).values,
                           "issue_dt": test["issue_dt"].values})
    by_grade = M.slice_report(scores, "grade", t_star, C.LGD, C.GOOD_MARGIN, min_n=1 if fixture else 200)
    by_purpose = M.slice_report(scores, "purpose", t_star, C.LGD, C.GOOD_MARGIN, min_n=1 if fixture else 200)

    out = {
        "data": {"source": "fixture (synthetic)" if fixture else "Lending Club accepted loans 2007 to 2018Q4, HF mirror of Kaggle wordsforthewise/lending-club, CC0 1.0",
                 "scope": f"{C.TERM_MONTHS} month loans issued {C.ISSUE_START} to {C.ISSUE_END}, resolved as Fully Paid or Charged Off/Default",
                 "n_train": int(len(train)), "n_calib": int(len(calib)), "n_test": int(len(test)),
                 "bad_rate_train": float(ytr.mean()), "bad_rate_calib": float(yca.mean()), "bad_rate_test": float(yte.mean()),
                 "split": {"train": f"issue_d <= {C.TRAIN_END}", "calib": f"{C.TRAIN_END} < issue_d <= {C.CALIB_END}", "test": f"issue_d > {C.CALIB_END}"},
                 "features": C.FEATURES},
        "assumptions": {"lgd": C.LGD, "good_margin": C.GOOD_MARGIN,
                        "note": "Stated assumptions as a share of principal, not Lending Club facts."},
        "models": results,
        "champion": {"model": champ, "calibration": method,
                     "selection": "model by calibration year AUC, calibrator by out of fold Brier on calibration year"},
        "threshold": {"chosen_on_calib_year": t_star, "theoretical_break_even": t_theory,
                      "test_at_chosen": chosen, "test_approve_all": approve_all,
                      "lift_vs_approve_all": chosen["net_value"] - approve_all["net_value"]},
        "grade_rule_baseline": grade_baseline,
        "model_at_grade_rule_approval_rate": model_matched,
        "lgd_sensitivity": sensitivity,
        "slices": {"grade": by_grade.to_dict("records"), "purpose": by_purpose.to_dict("records")},
    }
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    scores.to_parquet(out_dir / "test_scores.parquet", index=False)
    sweep_test.to_csv(out_dir / "threshold_sweep_test.csv", index=False)
    by_grade.to_csv(out_dir / "slices_grade.csv", index=False)
    by_purpose.to_csv(out_dir / "slices_purpose.csv", index=False)
    plot_calibration(yte, {f"{n} ({m})": test_probs[(n, m)] for n in raw for m in ["uncalibrated", method]},
                     fig_dir / "calibration_curve.png")
    plot_cost_curve(sweep_test, t_star, t_theory, approve_all["net_value"], fig_dir / "cost_vs_threshold.png")
    print(json.dumps({"champion": out["champion"], "test": results[champ][method],
                      "threshold": t_star, "test_at_chosen": chosen,
                      "lift_vs_approve_all": out["threshold"]["lift_vs_approve_all"]}, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    run(**vars(ap.parse_args()))
