# Changelog

## Unreleased
- Feature ablation with no pricing features (`src/ablation.py`, `make ablation`, `reports/ablation/`). Refits the LightGBM champion without grade, sub grade, interest rate, and installment, using the same split, calibration, cost assumptions, and threshold search. 2015 test AUC falls from 0.686 to 0.665 and net value from $85.6M to $76.2M; within grade AUC is unchanged. Adds a README section and 3 tests.

## 0.1.0 (2026-11-30)
- First release: origination only features with a leakage guard, out of time split, logistic regression and LightGBM, Platt and isotonic calibration, cost sensitive threshold, slices by grade and purpose, Streamlit explorer, static HTML report, tests and CI.
