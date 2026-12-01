"""Project configuration: paths, seed, scope, features, leakage guard, cost assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "sample_loans.csv"

RAW_FILE = RAW_DIR / "accepted_2007_to_2018Q4.csv"
# Public, no-auth mirror of the Kaggle "All Lending Club loan data" accepted file (CC0 1.0).
HF_URL = (
    "https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/"
    "resolve/main/accepted_2007_to_2018Q4.csv"
)
HF_SHA256 = "3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a"
KAGGLE_DATASET = "wordsforthewise/lending-club"

SEED = 42

# Scope: 36 month loans issued 2007 through 2015. Every loan in scope has reached
# its scheduled maturity by the end of the data (2018 Q4), so resolved outcomes are
# not biased toward early defaults or early payoffs.
TERM_MONTHS = 36
ISSUE_START = "2007-01-01"
ISSUE_END = "2015-12-31"
# Out of time split by issue date.
TRAIN_END = "2013-12-31"   # train: 2007 to 2013
CALIB_END = "2014-12-31"   # calibration and threshold selection: 2014
# test: 2015

BAD_STATUSES = {"Charged Off", "Default"}
GOOD_STATUSES = {"Fully Paid"}
# Everything else (Current, Late, In Grace Period, "Does not meet the credit policy" rows)
# is excluded.

TARGET = "is_bad"

NUMERIC_FEATURES = [
    "loan_amnt", "int_rate", "installment", "sub_grade_num", "emp_length_yrs",
    "annual_inc", "dti", "delinq_2yrs", "fico_mid", "inq_last_6mths", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc",
    "pub_rec_bankruptcies", "credit_hist_months", "loan_to_income",
]
CATEGORICAL_FEATURES = [
    "grade", "home_ownership", "verification_status", "purpose", "addr_state",
    "application_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Raw columns read from the CSV. All are known at origination except loan_status
# (target) and issue_d (used for the split, not as a feature).
RAW_COLUMNS = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status", "issue_d",
    "loan_status", "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "application_type",
]

# Leakage guard: fields that are only known after the loan is issued, or that
# encode the outcome. None of these may ever appear in the feature matrix.
LEAKAGE_GUARD = {
    "loan_status", "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    "funded_amnt_inv", "pymnt_plan", "policy_code", "initial_list_status",
    "debt_settlement_flag", "debt_settlement_flag_date", "settlement_status",
    "settlement_date", "settlement_amount", "settlement_percentage", "settlement_term",
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
    "deferral_term", "hardship_amount", "hardship_start_date", "hardship_end_date",
    "payment_plan_start_date", "hardship_length", "hardship_dpd",
    "hardship_loan_status", "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "issue_d", "id", "member_id", "url", "desc", "title", "emp_title", "zip_code",
}
LEAKAGE_PREFIXES = ("hardship_", "settlement_", "debt_settlement", "last_", "total_rec_", "out_prncp")

# Cost assumptions. These are stated assumptions for illustration, not facts
# about Lending Club economics. Both are expressed as a share of loan principal.
LGD = 0.60          # net loss on a defaulted loan after payments received and recoveries
GOOD_MARGIN = 0.10  # net lifetime margin on a loan that pays in full, after funding and servicing cost
