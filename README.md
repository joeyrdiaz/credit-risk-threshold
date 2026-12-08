# Credit risk threshold

A default model evaluated the way a credit officer would: by expected cost and calibration, not by AUC alone.

![Cost versus threshold](reports/figures/cost_vs_threshold.png)

## The question

If a lender approves every loan below some predicted probability of default, where should that line sit, and how much does the choice matter? AUC says how well a model ranks borrowers. It does not say whether a 12% score means 12% of those borrowers actually default, and it does not say what the approval rule is worth. This project answers both.

## Main result

On 283,026 Lending Club loans issued in 2015 (never seen in training):

| | Value |
|---|---|
| Champion model | LightGBM with isotonic calibration |
| ROC AUC / PR AUC | 0.686 / 0.257 (logistic regression baseline: 0.679 / 0.253) |
| Brier score / calibration error | 0.1202 / 0.019 |
| Threshold chosen on 2014 loans | decline at predicted default probability 0.140 or above |
| Break even threshold implied by the assumptions | 0.143 |
| Approval rate at that threshold | 59.7% |
| Default rate, approved loans | 9.2%, versus 14.9% if every loan is approved |
| Net value under the stated assumptions | +$85.6M, versus a $4.7M loss if every loan is approved |

The threshold picked by searching the 2014 data (0.140) lands almost exactly on the break even point the cost assumptions imply (0.143). That only happens when the probabilities are calibrated, which is the point of the exercise.

At a matched approval rate, the model also beats a simple "approve grades A to C" rule: 82.3% approved with an 11.96% default rate and $56.4M net value, versus 84.5% approved with a 12.44% default rate and $50.8M for the grade rule.

All dollar values depend on two stated assumptions, below. They are illustrations, not Lending Club economics.

## Data

* **Source:** Lending Club accepted loans, 2007 to 2018 Q4, from the Kaggle dataset "All Lending Club loan data" by Nathan George ([wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club)), license **CC0 1.0 (public domain)**.
* **Download used here:** a public, no login mirror of the same file on Hugging Face, [codesignal/lending-club-loan-accepted](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted) (CC0 1.0). The script verifies its SHA256. The Kaggle route is also supported (`--source kaggle`, needs your own Kaggle key).
* **Raw data is never committed.** `data/raw/` and `data/processed/` are gitignored.
* **Scope:** 36 month loans issued 2007 through 2015. Every one of them reached its scheduled maturity by the end of the data, so outcomes are not biased toward early defaults or early payoffs, which is a common silent error when people include 2016 to 2018 vintages.
* **Target:** 1 for `Charged Off` or `Default`, 0 for `Fully Paid`. Current, late, and grace period loans are excluded, as are the "Does not meet the credit policy" rows.
* **Split by issue date:** train 2007 to 2013 (172,988 loans), calibration and threshold selection 2014 (162,570), test 2015 (283,026).

Citation: George, N. (2019). *All Lending Club loan data* [Data set]. Kaggle. https://www.kaggle.com/datasets/wordsforthewise/lending-club

## Method

1. **Origination features only.** 25 features known when the loan is approved: amount, rate, installment, grade and sub grade, FICO range, DTI, income, employment length, credit history length, delinquencies, inquiries, revolving balance and utilization, purpose, state, and a few more. The loader reads an allowlist of columns, and `src/leakage.py` holds an explicit guard list of post issuance fields (`total_pymnt`, `recoveries`, `last_pymnt_d`, `last_fico_range_*`, `out_prncp`, hardship and settlement fields, and others). The pipeline fails if any of them reaches the feature matrix, and tests enforce it.
2. **Two models.** A logistic regression baseline (median imputation, scaling, one hot categories) and LightGBM.
3. **Calibration.** Platt scaling and isotonic regression, each fitted on the 2014 loans. The model is chosen by 2014 AUC and the calibrator by out of fold Brier score on 2014. The 2015 test year is used only for reporting.
4. **Cost sensitive threshold.** Approving a loan of amount A earns `A x margin` if it pays in full and loses `A x LGD` if it defaults. The threshold that maximizes net value on 2014 is applied to 2015.
5. **Error slices** by grade and by loan purpose: default rate, mean prediction, calibration gap, AUC within the slice, and approval rate.
6. Everything is written to [`reports/metrics.json`](reports/metrics.json). A static report is in `reports/report.html`.

### Stated assumptions (not facts)

| Assumption | Value | Meaning |
|---|---|---|
| Loss given default (LGD) | 0.60 | net loss on a defaulted loan as a share of principal, after payments received and recoveries |
| Margin on a good loan | 0.10 | net lifetime margin on a loan that pays in full, after funding and servicing cost |

Sensitivity, threshold re chosen on 2014 each time:

| LGD | Threshold | 2015 approval rate |
|---|---|---|
| 0.4 | 0.190 | 79.3% |
| 0.5 | 0.165 | 70.2% |
| 0.6 | 0.140 | 59.7% |
| 0.7 | 0.120 | 50.8% |
| 0.8 | 0.105 | 44.8% |

![Calibration curve](reports/figures/calibration_curve.png)

## What the slices show

* Within a single grade the model ranks borrowers only modestly (AUC 0.56 to 0.62). That suggests much of the ranking power comes from risk Lending Club already priced into grade and rate.
* The 2015 cohort defaulted more than 2014 predicted (14.9% observed, 13.0% mean prediction). The gap is largest in grades D to G, where predictions run 4 to 13 points low. In production that would trigger recalibration on recent vintages.
* Small business loans have the highest default rate of any large purpose group (23.0%) and are approved least often (11.7%).

## Ablation: how much of the ranking is Lending Club's own pricing?

Dropping grade, sub grade, interest rate, and the installment that encodes the rate lowers 2015 test AUC from 0.686 to 0.665 and net value from $85.6M to $76.2M, so the model keeps $80.9M of its $90.2M gain over approving everyone. Within a grade the ablated model ranks borrowers just as well (AUC 0.592 weighted across grades, versus 0.589 for the champion), so the within grade signal comes from borrower features, not from pricing. A model that sees only the three pricing features reaches AUC 0.671 and $83.1M, which means pricing alone does most of the work and the other 22 features add about 0.015 AUC and $2.4M on top of it. Calibration holds up without pricing (Brier 0.1215 versus 0.1202, calibration error 0.014 versus 0.019). The champion's edge over pricing alone is modest, and borrower data without Lending Club's rate or grade lands within 0.02 AUC of the champion.

| 2015 test loans | Champion | No pricing | Pricing only |
|---|---|---|---|
| Features | 25 | 21 | 3 |
| ROC AUC / PR AUC | 0.686 / 0.257 | 0.665 / 0.244 | 0.671 / 0.243 |
| Brier / calibration error | 0.1202 / 0.019 | 0.1215 / 0.014 | 0.1214 / 0.022 |
| Threshold chosen on 2014 | 0.140 | 0.135 | 0.125 |
| Approval rate | 59.7% | 56.1% | 56.0% |
| Default rate, approved | 9.2% | 9.5% | 9.1% |
| Net value | $85.6M | $76.2M | $83.1M |
| Within grade AUC (weighted) | 0.589 | 0.592 | 0.535 |

Same split, LightGBM settings, seed, cost assumptions, calibrator selection rule, and threshold search as the champion. The calibrator rule picked Platt over isotonic for the ablated model by a margin of 0.000005 in out of fold Brier. Full numbers are in [`reports/ablation/`](reports/ablation/), reproduced with `make ablation`.

![Ablation comparison](reports/ablation/ablation_comparison.png)

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
make setup      # pinned requirements
make data       # about 1.7 GB download, checksum verified
make features train report
make test       # 29 tests on a small synthetic fixture
make ablation   # feature ablation with no pricing features
make app        # Streamlit threshold explorer
```

The full pipeline runs in about a minute on a laptop with 16 GB of RAM. Seed is fixed at 42.

## Streamlit app

`app/streamlit_app.py` reads the 2015 test scores and lets you move the threshold, LGD, and margin. It shows approval rate, default rate among approved loans, expected cost, net value per dollar lent, a cost curve, a one applicant scorer, and the slice tables.

## Repository layout

```
src/config.py         scope, features, leakage guard, cost assumptions
src/download_data.py  download with checksum (Hugging Face mirror or Kaggle)
src/data.py           target, origination features, time split
src/leakage.py        leakage guard
src/metrics.py        AUC, PR AUC, Brier, calibration error, calibrators, cost and threshold code
src/train.py          models, calibration, threshold, slices, metrics.json, charts
src/ablation.py       feature ablation: refit the champion without pricing features
src/report.py         static HTML report
src/make_fixture.py   synthetic fixture with the real column schema, for tests and CI only
app/                  Streamlit app
tests/                pytest suite
```

## Limitations

* The LGD and margin are assumptions. Real loss given default varies by grade and by how long a loan pays before charge off, and real margins depend on funding cost. The sensitivity table shows how the threshold moves.
* Lending Club only shows loans it already approved, so the model never sees the applicants it rejected (reject inference is out of scope). Grade and rate are themselves outputs of Lending Club's own model.
* One test year. 2015 drifted worse than 2014, which hurts calibration in the riskier grades.
* Net value ignores prepayment timing, the time value of money, and capital cost.
* Educational project on public data. It is not a lending recommendation.

## License

Code: MIT. Data: CC0 1.0, from the source above, not redistributed here.
