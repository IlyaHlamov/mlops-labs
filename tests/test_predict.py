"""Проверки модуля предсказания: те же признаки, что и в пайплайне."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import featurize, predict, prepare, schema
from tests.conftest import TARGET, make_raw

DROP = ["fnlwgt", "education"]
CATEGORICAL = [c for c in schema.CATEGORICAL_COLUMNS if c != "education"]
PARAMS = {
    "data": {"target": TARGET, "drop": DROP},
    "featurize": {"categorical": CATEGORICAL, "min_category_freq": 0.01},
}


def train_frame() -> pd.DataFrame:
    return prepare.clean(make_raw(200), TARGET)


def fitted() -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict]:
    frame = train_frame()
    built, categories = featurize.build(
        frame,
        target=TARGET,
        drop=DROP,
        categories=None,
        min_freq=0.01,
        cat_columns=CATEGORICAL,
    )
    features = [column for column in built.columns if column != TARGET]
    return frame, built, features, categories


def test_prepare_features_matches_pipeline() -> None:
    frame, built, features, categories = fitted()
    prepared = predict.prepare_features(frame, PARAMS, features, categories)
    pd.testing.assert_frame_equal(prepared, built[features])


def test_columns_match_model_order() -> None:
    frame, _, features, categories = fitted()
    reversed_order = list(reversed(features))
    prepared = predict.prepare_features(frame, PARAMS, reversed_order, categories)
    assert list(prepared.columns) == reversed_order


def test_missing_feature_becomes_empty_column() -> None:
    frame, _, features, categories = fitted()
    prepared = predict.prepare_features(
        frame, PARAMS, [*features, "no_such_feature"], categories
    )
    assert prepared["no_such_feature"].isna().all()


def test_predict_frame_returns_prediction_and_probability() -> None:
    frame, built, features, categories = fitted()
    model = LogisticRegression(max_iter=2000).fit(built[features], built[TARGET])
    result = predict.predict_frame(frame, PARAMS, model, features, categories)
    assert len(result) == len(frame)
    assert {"prediction", "probability"} <= set(result.columns)
    assert set(result["prediction"].unique()) <= {0, 1}
    assert result["probability"].between(0.0, 1.0).all()


def test_predict_does_not_need_target_column() -> None:
    frame, _, features, categories = fitted()
    without_target = frame.drop(columns=[TARGET])
    prepared = predict.prepare_features(without_target, PARAMS, features, categories)
    assert list(prepared.columns) == features
