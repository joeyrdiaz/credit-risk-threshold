import json

from src import config as C
from src.train import run


def test_end_to_end_on_fixture():
    out = run(fixture=True)
    m = json.loads((C.REPORTS_DIR / "fixture" / "metrics.json").read_text())
    assert m["champion"]["model"] in {"logreg", "lightgbm"}
    assert 0 < m["threshold"]["chosen_on_calib_year"] < 1
    assert (C.REPORTS_DIR / "fixture" / "figures" / "calibration_curve.png").exists()
    assert out["data"]["n_test"] > 0
