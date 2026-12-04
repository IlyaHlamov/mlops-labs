"""Тесты пайплайна: схема, разбиение, признаки и метрики.

Тесты не обращаются к сети и к данным из хранилища DVC: они строят маленькие
кадры в памяти. Запуск: pytest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import featurize, prepare, schema


def make_frame(rows: int = 40) -> pd.DataFrame:
    """Минимальный корректный набор в формате Adult."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "age": rng.integers(20, 60, rows),
            "workclass": rng.choice(["Private", "State-gov"], rows),
            "fnlwgt": rng.integers(10_000, 400_000, rows),
            "education": rng.choice(["Bachelors", "HS-grad"], rows),
            "education_num": rng.integers(1, 16, rows),
            "marital_status": rng.choice(["Never-married", "Married-civ-spouse"], rows),
            "occupation": rng.choice(["Tech-support", "Sales"], rows),
            "relationship": rng.choice(["Not-in-family", "Husband"], rows),
            "race": rng.choice(["White", "Black"], rows),
            "sex": rng.choice(["Male", "Female"], rows),
            "capital_gain": rng.integers(0, 10_000, rows),
            "capital_loss": rng.integers(0, 2_000, rows),
            "hours_per_week": rng.integers(10, 60, rows),
            "native_country": rng.choice(["United-States", "Mexico"], rows),
            "income": rng.choice(["<=50K", ">50K"], rows),
        }
    )
    return frame


def test_schema_accepts_valid_frame() -> None:
    validated = schema.validate_raw(make_frame())
    assert len(validated) == 40


def test_schema_rejects_out_of_range_age() -> None:
    frame = make_frame()
    frame.loc[0, "age"] = 120
    with pytest.raises(schema.SchemaError, match="age"):
        schema.validate_raw(frame)


def test_schema_rejects_unknown_target() -> None:
    frame = make_frame()
    frame.loc[0, "income"] = "50-100K"
    with pytest.raises(schema.SchemaError, match="income"):
        schema.validate_raw(frame)


def test_clean_maps_question_marks_and_target() -> None:
    frame = make_frame()
    frame.loc[0, "workclass"] = "?"
    cleaned = prepare.clean(frame, "income")
    assert "Unknown" in set(cleaned["workclass"])
    assert set(cleaned["income"].unique()) <= {0, 1}


def test_split_by_age_puts_oldest_into_test() -> None:
    frame = prepare.clean(make_frame(200), "income")
    train, test = prepare.split(frame, 0.25, "by_age", 42)
    assert len(test) == 50
    assert train["age"].max() <= test["age"].min()


def test_split_random_keeps_target_share() -> None:
    frame = prepare.clean(make_frame(400), "income")
    train, test = prepare.split(frame, 0.25, "random", 42)
    assert len(train) + len(test) == len(frame)
    assert abs(train["income"].mean() - test["income"].mean()) < 0.15


def test_featurize_is_deterministic_and_aligned() -> None:
    frame = prepare.clean(make_frame(200), "income")
    train, test = prepare.split(frame, 0.25, "random", 42)
    drop = ["fnlwgt", "education"]
    cat_columns = [c for c in schema.CATEGORICAL_COLUMNS if c != "education"]

    x_train, categories = featurize.build(
        train,
        "income",
        drop=drop,
        categories=None,
        min_freq=0.01,
        cat_columns=cat_columns,
    )
    x_test, _ = featurize.build(
        test,
        "income",
        drop=drop,
        categories=categories,
        min_freq=0.01,
        cat_columns=cat_columns,
    )
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0.0)

    assert list(x_train.columns) == list(x_test.columns)
    assert "income" in x_train.columns
    assert {"capital_net", "has_capital", "is_married", "over_40_hours"} <= set(
        x_train.columns
    )
    assert x_train.isna().sum().sum() == 0

    again, _ = featurize.build(
        train,
        "income",
        drop=drop,
        categories=None,
        min_freq=0.01,
        cat_columns=cat_columns,
    )
    pd.testing.assert_frame_equal(x_train, again)
