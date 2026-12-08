import json

import pandas as pd

from src import config as C
from src import ablation as A
from src.data import load_raw, prepare


def test_no_pricing_drops_rate_grade_and_installment():
    feats = [f for f in C.FEATURES if f not in A.VARIANTS["no_pricing"]]
    for dropped in ["int_rate", "grade", "sub_grade_num", "installment"]:
        assert dropped not in feats
    assert len(feats) == len(C.FEATURES) - 4
    # nothing else changed: the remaining features keep their original order
    assert feats == [f for f in C.FEATURES if f not in {"int_rate", "grade", "sub_grade_num", "installment"}]


def test_installment_is_an_amortization_of_amount_and_rate():
    df = prepare(load_raw(C.FIXTURE_PATH))
    r = df["int_rate"] / 1200
    implied = df["loan_amnt"] * r / (1 - (1 + r) ** -36)
    assert (implied - df["installment"]).abs().median() < 0.05


def test_ablation_runs_on_fixture():
    results, overlap, matched = A.main(fixture=True)
    out = C.REPORTS_DIR / "fixture" / "ablation"
    assert (out / "ablation_results.csv").exists()
    assert (out / "ablation_comparison.png").exists()
    table = pd.read_csv(out / "ablation_results.csv")
    assert len(table) == 4
    assert set(results["no_pricing"]["features"]).isdisjoint({"int_rate", "grade", "sub_grade_num", "installment"})
    assert abs(sum(overlap.values()) - 1) < 1e-9
    json.loads((out / "ablation_metrics.json").read_text())
