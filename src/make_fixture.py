"""Generate a small SYNTHETIC fixture with the real Lending Club column schema.

Values are random and do not describe any real borrower. Used only for tests and CI.
Includes post issuance columns on purpose so the leakage guard is exercised.
"""
import numpy as np
import pandas as pd

from src import config as C


def make(n=3000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    grades = np.array(list("ABCDEFG"))
    g_idx = rng.choice(7, n, p=[.18, .28, .27, .15, .08, .03, .01])
    sub = rng.integers(1, 6, n)
    rate = 6 + g_idx * 3.5 + sub * 0.6 + rng.normal(0, 0.5, n)
    amt = rng.integers(10, 141, n) * 250.0
    fico_low = np.clip(780 - g_idx * 18 + rng.normal(0, 20, n), 660, 845).round() // 5 * 5
    dti = np.clip(rng.gamma(4, 4.5, n), 0, 45).round(2)
    inc = np.exp(rng.normal(11.1, 0.5, n)).round(-2)
    logit = -3.2 + 0.45 * g_idx + 0.03 * (dti - 18) - 0.01 * (fico_low - 700) + rng.normal(0, 0.3, n)
    bad = rng.random(n) < 1 / (1 + np.exp(-logit))
    years = rng.integers(2008, 2016, n)
    months = rng.integers(1, 13, n)
    issue = pd.to_datetime({"year": years, "month": months, "day": 1})
    status = np.where(bad, "Charged Off", "Fully Paid").astype(object)
    other = rng.random(n)
    status[other < 0.05] = "Current"
    status[(other >= 0.05) & (other < 0.07)] = "Late (31-120 days)"
    status[(other >= 0.07) & (other < 0.075)] = "Default"
    ecl = issue - pd.to_timedelta(rng.integers(36, 360, n) * 30, unit="D")
    term = np.where(rng.random(n) < 0.8, " 36 months", " 60 months")
    inst = (amt * (rate / 1200) / (1 - (1 + rate / 1200) ** -36)).round(2)
    df = pd.DataFrame({
        "id": np.arange(n), "loan_amnt": amt, "funded_amnt": amt, "funded_amnt_inv": amt,
        "term": term, "int_rate": rate.round(2), "installment": inst,
        "grade": grades[g_idx], "sub_grade": [f"{grades[g]}{s}" for g, s in zip(g_idx, sub)],
        "emp_length": rng.choice(["< 1 year", "1 year", "3 years", "5 years", "10+ years", None], n),
        "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n),
        "annual_inc": inc, "verification_status": rng.choice(["Not Verified", "Verified", "Source Verified"], n),
        "issue_d": issue.dt.strftime("%b-%Y"), "loan_status": status,
        "purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase"], n, p=[.55, .22, .08, .1, .05]),
        "addr_state": rng.choice(["CA", "TX", "NY", "FL", "IL"], n), "dti": dti,
        "delinq_2yrs": rng.poisson(0.3, n).astype(float), "earliest_cr_line": ecl.dt.strftime("%b-%Y"),
        "fico_range_low": fico_low, "fico_range_high": fico_low + 4,
        "inq_last_6mths": rng.poisson(0.7, n).astype(float), "open_acc": rng.integers(2, 30, n).astype(float),
        "pub_rec": rng.poisson(0.2, n).astype(float), "revol_bal": rng.gamma(2, 8000, n).round(),
        "revol_util": rng.uniform(0, 100, n).round(1), "total_acc": rng.integers(5, 60, n).astype(float),
        "mort_acc": rng.poisson(1.5, n).astype(float), "pub_rec_bankruptcies": rng.poisson(0.1, n).astype(float),
        "application_type": "Individual",
        # Post issuance fields, present in the real file, must never become features:
        "total_pymnt": np.where(bad, amt * 0.5, amt * 1.15).round(2),
        "recoveries": np.where(bad, amt * 0.05, 0).round(2),
        "last_pymnt_d": issue.dt.strftime("%b-%Y"),
        "last_fico_range_high": fico_low,
    })
    return df


if __name__ == "__main__":
    C.FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    make().to_csv(C.FIXTURE_PATH, index=False)
    print("wrote", C.FIXTURE_PATH)
