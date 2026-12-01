"""Leakage guard: fail loudly if any post issuance field reaches the model."""
from src.config import LEAKAGE_GUARD, LEAKAGE_PREFIXES


class LeakageError(ValueError):
    pass


def leaked_columns(columns):
    cols = list(columns)
    return sorted(c for c in cols if c in LEAKAGE_GUARD or c.startswith(LEAKAGE_PREFIXES))


def assert_no_leakage(columns):
    bad = leaked_columns(columns)
    if bad:
        raise LeakageError(f"Post issuance or outcome fields in features: {bad}")
    return True
