"""Load raw Lending Club data, build the target, engineer origination features, split by date."""
import argparse

import numpy as np
import pandas as pd

from src import config as C
from src.leakage import assert_no_leakage


def load_raw(path=None, nrows=None):
    path = path or C.RAW_FILE
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in C.RAW_COLUMNS if c in header]
    return pd.read_csv(path, usecols=usecols, nrows=nrows, low_memory=False)


def build_target(df):
    """1 for Charged Off or Default, 0 for Fully Paid. Drops every other status."""
    keep = df["loan_status"].isin(C.BAD_STATUSES | C.GOOD_STATUSES)
    out = df.loc[keep].copy()
    out[C.TARGET] = out["loan_status"].isin(C.BAD_STATUSES).astype(int)
    return out


def _emp_length_years(s):
    s = s.astype("string").str.strip()
    years = s.str.extract(r"(\d+)")[0].astype(float)
    years = years.where(~s.str.startswith("<", na=False), 0.0)
    return years


def engineer(df):
    out = df.copy()
    out["issue_dt"] = pd.to_datetime(out["issue_d"], format="%b-%Y")
    out["term_months"] = out["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    if out["int_rate"].dtype == object:
        out["int_rate"] = out["int_rate"].str.rstrip("%").astype(float)
    if out["revol_util"].dtype == object:
        out["revol_util"] = out["revol_util"].str.rstrip("%").astype(float)
    grades = "ABCDEFG"
    sg = out["sub_grade"].astype(str)
    out["sub_grade_num"] = sg.str[0].map({g: i for i, g in enumerate(grades)}) * 5 + pd.to_numeric(sg.str[1], errors="coerce") - 1
    out["emp_length_yrs"] = _emp_length_years(out["emp_length"])
    out["fico_mid"] = (out["fico_range_low"] + out["fico_range_high"]) / 2
    ecl = pd.to_datetime(out["earliest_cr_line"], format="%b-%Y", errors="coerce")
    out["credit_hist_months"] = ((out["issue_dt"] - ecl).dt.days / 30.44).round()
    out["loan_to_income"] = out["loan_amnt"] / out["annual_inc"].replace(0, np.nan)
    for c in C.CATEGORICAL_FEATURES:
        out[c] = out[c].astype("string").fillna("missing")
    return out


def scope(df):
    m = (
        (df["term_months"] == C.TERM_MONTHS)
        & (df["issue_dt"] >= C.ISSUE_START)
        & (df["issue_dt"] <= C.ISSUE_END)
    )
    return df.loc[m].copy()


def time_split(df, train_end=C.TRAIN_END, calib_end=C.CALIB_END):
    train = df[df["issue_dt"] <= train_end]
    calib = df[(df["issue_dt"] > train_end) & (df["issue_dt"] <= calib_end)]
    test = df[df["issue_dt"] > calib_end]
    return train, calib, test


def prepare(raw, apply_scope=True):
    df = engineer(build_target(raw))
    if apply_scope:
        df = scope(df)
    assert_no_leakage(C.FEATURES)
    cols = C.FEATURES + [C.TARGET, "issue_dt", "loan_amnt_raw"]
    df["loan_amnt_raw"] = df["loan_amnt"]
    return df[cols].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true", help="use the small synthetic test fixture")
    args = ap.parse_args()
    path = C.FIXTURE_PATH if args.fixture else C.RAW_FILE
    df = prepare(load_raw(path))
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = C.PROCESSED_DIR / ("loans_fixture.parquet" if args.fixture else "loans.parquet")
    df.to_parquet(out, index=False)
    print(f"wrote {out} rows={len(df)} bad_rate={df[C.TARGET].mean():.4f}")


if __name__ == "__main__":
    main()
