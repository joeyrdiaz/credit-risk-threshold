import pandas as pd
import pytest

from src import config as C
from src.data import build_target, engineer, load_raw, prepare, scope, time_split


@pytest.fixture(scope="module")
def raw():
    return load_raw(C.FIXTURE_PATH)


def test_raw_shape_and_schema(raw):
    assert len(raw) == 3000
    assert set(C.RAW_COLUMNS) <= set(raw.columns)
    # load_raw reads only the allowlisted columns, so post issuance fields never load
    assert "total_pymnt" not in raw.columns


def test_target_excludes_unresolved(raw):
    df = build_target(raw)
    assert set(df["loan_status"].unique()) <= C.BAD_STATUSES | C.GOOD_STATUSES
    assert not df["loan_status"].isin(["Current", "Late (31-120 days)"]).any()
    assert (df[C.TARGET] == df["loan_status"].isin(C.BAD_STATUSES)).all()
    assert df.loc[df["loan_status"] == "Default", C.TARGET].eq(1).all()


def test_scope_is_36_month_through_2015(raw):
    df = scope(engineer(build_target(raw)))
    assert (df["term_months"] == 36).all()
    assert df["issue_dt"].max() <= pd.Timestamp(C.ISSUE_END)


def test_prepare_columns_and_no_nulls_in_target(raw):
    df = prepare(raw)
    assert list(df.columns[: len(C.FEATURES)]) == C.FEATURES
    assert df[C.TARGET].isin([0, 1]).all()


def test_time_split_is_ordered_and_disjoint(raw):
    tr, ca, te = time_split(prepare(raw))
    assert tr["issue_dt"].max() < ca["issue_dt"].min()
    assert ca["issue_dt"].max() < te["issue_dt"].min()
    assert len(tr) + len(ca) + len(te) == len(prepare(raw))


def test_emp_length_parsing():
    df = pd.DataFrame({"emp_length": ["< 1 year", "10+ years", "3 years", None]})
    from src.data import _emp_length_years
    out = _emp_length_years(df["emp_length"]).tolist()
    assert out[:3] == [0.0, 10.0, 3.0] and pd.isna(out[3])
