"""Этап featurize: построение матрицы признаков.

Что удаляется и почему:

* ``fnlwgt`` — вес наблюдения при сборе набора, к клиенту отношения не имеет;
* ``education`` — текстовый дубль ``education_num``, даёт те же сведения;
* ``capital_gain`` и ``capital_loss`` остаются, но сворачиваются в ``capital_net``.

Категориальные признаки кодируются one-hot. Редкие значения (доля меньше
``min_category_freq``) сводятся в категорию «Other», а список колонок фиксируется
по обучающей части: тест получает ровно те же колонки, иначе встречающаяся только
в тесте страна превратилась бы в признак, которого модель не видела.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.utils import ensure_parent, get_logger, load_params

log = get_logger("featurize")

IN = {
    "train": Path("data/processed/train.csv"),
    "test": Path("data/processed/test.csv"),
}
OUT = {"train": Path("data/features/train.csv"), "test": Path("data/features/test.csv")}
CATEGORIES_OUT = Path("data/features/categories.json")

OTHER = "Other"


def add_engineered(features: pd.DataFrame) -> pd.DataFrame:
    """Простые признаки, которые считаются по одной строке без знания будущего."""
    result = features.copy()
    result["capital_net"] = result["capital_gain"] - result["capital_loss"]
    result["has_capital"] = (result["capital_net"] > 0).astype(float)
    result["is_married"] = (
        result["marital_status"].isin(["Married-civ-spouse", "Married-AF-spouse"])
    ).astype(float)
    result["over_40_hours"] = (result["hours_per_week"] > 40).astype(float)
    return result.drop(columns=["capital_gain", "capital_loss"])


def fit_categories(features: pd.DataFrame, columns: list[str], min_freq: float) -> dict:
    """Запоминает частые значения каждой категориальной колонки по обучающей части."""
    categories: dict[str, list[str]] = {}
    for column in columns:
        share = features[column].value_counts(normalize=True)
        categories[column] = sorted(share[share >= min_freq].index)
    return categories


def encode(features: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """One-hot по зафиксированным категориям, редкие и новые значения — в «Other»."""
    mapped = features.copy()
    for column, allowed in categories.items():
        mapped[column] = mapped[column].where(mapped[column].isin(allowed), OTHER)

    dummies = pd.get_dummies(
        mapped[list(categories)], columns=list(categories), dtype=float
    )
    # Список колонок перечисляется явно, чтобы тест получил тот же набор, что
    # обучение. Дубликаты отсеиваются: значение категории может совпасть
    # с названием корзины «Other» (так бывает у колонки race), и тогда одна
    # и та же колонка попала бы в матрицу дважды.
    expected: list[str] = []
    for column, values in categories.items():
        for value in [*values, OTHER]:
            name = f"{column}_{value}"
            if name not in expected:
                expected.append(name)
    dummies = dummies.reindex(columns=expected, fill_value=0.0)

    numeric = mapped.drop(columns=list(categories))
    return pd.concat([numeric, dummies], axis=1)


def build(
    frame: pd.DataFrame,
    target: str,
    drop: list[str],
    categories: dict | None,
    min_freq: float,
    cat_columns: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Готовит матрицу признаков; при categories=None категории вычисляются здесь."""
    to_drop = [c for c in drop if c in frame.columns]
    features = frame.drop(columns=to_drop, errors="ignore")
    features = add_engineered(features)
    cat_columns = [c for c in cat_columns if c in features.columns]

    if categories is None:
        categories = fit_categories(features, cat_columns, min_freq)

    encoded = encode(features, categories)
    ordered = [c for c in encoded.columns if c != target]
    if target in encoded.columns:
        ordered.append(target)  # при предсказании целевой колонки нет
    return encoded[ordered], categories


def save_categories(categories: dict, path: Path = CATEGORIES_OUT) -> Path:
    """Сохраняет категории, чтобы предсказание кодировало строки как обучение."""
    ensure_parent(path).write_text(
        json.dumps(categories, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def load_categories(path: Path = CATEGORIES_OUT) -> dict:
    """Читает категории, зафиксированные на обучающей части."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    params = load_params()
    target = params["data"]["target"]
    drop = list(params["data"]["drop"])
    min_freq = float(params["featurize"]["min_category_freq"])
    cat_columns = list(params["featurize"]["categorical"])
    feature_params = (target, drop, None, min_freq, cat_columns)

    train_frame, categories = build(pd.read_csv(IN["train"]), *feature_params)
    train_frame.to_csv(ensure_parent(OUT["train"]), index=False)
    save_categories(categories)
    log.info(
        "train: %d строк, признаков %d",
        len(train_frame),
        train_frame.shape[1] - 1,
    )

    test_frame, _ = build(
        pd.read_csv(IN["test"]), target, drop, categories, min_freq, cat_columns
    )
    test_frame = test_frame.reindex(columns=train_frame.columns, fill_value=0.0)
    test_frame.to_csv(ensure_parent(OUT["test"]), index=False)
    log.info("test: %d строк, признаков %d", len(test_frame), test_frame.shape[1] - 1)


if __name__ == "__main__":
    main()
