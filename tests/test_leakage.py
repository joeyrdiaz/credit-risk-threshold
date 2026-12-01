import pytest

from src import config as C
from src.leakage import LeakageError, assert_no_leakage, leaked_columns


def test_feature_list_is_clean():
    assert assert_no_leakage(C.FEATURES)
    assert C.TARGET not in C.FEATURES


@pytest.mark.parametrize("col", ["total_pymnt", "recoveries", "last_pymnt_d", "loan_status",
                                 "last_fico_range_high", "hardship_flag", "settlement_amount", "out_prncp"])
def test_guard_catches_post_issuance_fields(col):
    with pytest.raises(LeakageError):
        assert_no_leakage(C.FEATURES + [col])


def test_prefix_rule_catches_unlisted_fields():
    assert leaked_columns(["hardship_new_field", "fico_mid"]) == ["hardship_new_field"]


def test_raw_columns_only_origination():
    allowed_non_features = {"loan_status", "issue_d"}
    assert leaked_columns(set(C.RAW_COLUMNS) - allowed_non_features) == []
