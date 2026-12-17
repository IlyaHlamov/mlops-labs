"""Проверки схемы исходных данных средствами Pandera."""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.schema import validate_raw, violation_table
from tests.conftest import make_raw


def good_frame() -> pd.DataFrame:
    return make_raw(rows=10)


def test_valid_frame_passes() -> None:
    assert len(validate_raw(good_frame())) == 10


def test_age_out_of_range_is_rejected() -> None:
    frame = good_frame()
    frame.loc[0, "age"] = 130
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_negative_hours_are_rejected() -> None:
    frame = good_frame()
    frame.loc[1, "hours_per_week"] = -3
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_unknown_income_value_is_rejected() -> None:
    frame = good_frame()
    frame.loc[2, "income"] = "PVP"
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_missing_value_is_rejected() -> None:
    frame = good_frame()
    frame.loc[3, "age"] = None
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_missing_column_is_reported() -> None:
    with pytest.raises(SchemaErrors):
        validate_raw(good_frame().drop(columns=["income"]))


def test_lazy_validation_collects_all_violations() -> None:
    frame = good_frame()
    frame.loc[0, "age"] = 130
    frame.loc[1, "income"] = "PVP"
    frame.loc[2, "hours_per_week"] = -5
    table = violation_table(frame)
    assert {"age", "income", "hours_per_week"} <= set(table["column"])
    assert len(table) >= 3
