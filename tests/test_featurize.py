"""Проверки подготовки признаков: утечки, инженерия, кодирование, разбиение."""

from __future__ import annotations

from src import featurize, prepare, schema
from tests.conftest import TARGET, make_raw

DROP = ["fnlwgt", "education"]
CATEGORICAL = [c for c in schema.CATEGORICAL_COLUMNS if c != "education"]


def build(frame, categories=None):
    return featurize.build(
        frame,
        target=TARGET,
        drop=DROP,
        categories=categories,
        min_freq=0.01,
        cat_columns=CATEGORICAL,
    )


def test_leakage_columns_are_dropped(processed_frame) -> None:
    built, _ = build(processed_frame)
    assert {"fnlwgt", "education", "capital_gain", "capital_loss"}.isdisjoint(
        built.columns
    )
    assert built.columns[-1] == TARGET


def test_engineered_features_are_computed(processed_frame) -> None:
    built, _ = build(processed_frame)
    assert {"capital_net", "has_capital", "is_married", "over_40_hours"} <= set(
        built.columns
    )
    row = processed_frame.iloc[0]
    assert built.iloc[0]["capital_net"] == row["capital_gain"] - row["capital_loss"]
    assert built.iloc[0]["over_40_hours"] == float(row["hours_per_week"] > 40)


def test_train_and_test_columns_match() -> None:
    train = prepare.clean(make_raw(200), TARGET)
    test = prepare.clean(make_raw(50, seed=7), TARGET)
    built_train, categories = build(train)
    built_test, _ = build(test, categories)
    assert list(built_test.columns) == list(built_train.columns)


def test_unseen_category_goes_to_other() -> None:
    train = prepare.clean(make_raw(200), TARGET)
    test = prepare.clean(make_raw(50, seed=7), TARGET)
    test.loc[0, "native_country"] = "Canada"
    _, categories = build(train)
    built_test, _ = build(test, categories)
    assert "native_country_Canada" not in built_test.columns
    assert "native_country_Other" in built_test.columns
    assert built_test.loc[0, "native_country_Other"] == 1.0


def test_category_named_other_does_not_duplicate_columns() -> None:
    frame = prepare.clean(make_raw(200), TARGET)
    frame["race"] = "Other"
    built, _ = build(frame)
    assert built.columns.is_unique
    assert list(built.columns).count("race_Other") == 1


def test_build_is_deterministic(processed_frame) -> None:
    first, _ = build(processed_frame)
    second, _ = build(processed_frame)
    assert first.equals(second)


def test_split_by_age_puts_oldest_into_test() -> None:
    cleaned = prepare.clean(make_raw(200), TARGET)
    train, test = prepare.split(cleaned, 0.25, "by_age", 42)
    assert len(test) == 50
    assert train["age"].max() <= test["age"].min()


def test_clean_maps_question_marks_and_target() -> None:
    frame = make_raw(50)
    frame.loc[0, "workclass"] = "?"
    cleaned = prepare.clean(frame, TARGET)
    assert "Unknown" in set(cleaned["workclass"])
    assert set(cleaned[TARGET].unique()) <= {0, 1}


def test_categories_round_trip(tmp_path) -> None:
    categories = {"sex": ["Female", "Male"]}
    path = featurize.save_categories(categories, tmp_path / "categories.json")
    assert featurize.load_categories(path) == categories
