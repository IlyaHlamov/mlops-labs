"""Схема исходного набора Adult / Census Income и её проверка.

Проверки описаны явным кодом, а не библиотекой валидации: так правило видно
в диффе, его легко прочитать на защите и не нужно тянуть лишнюю зависимость.
Каждое нарушение останавливает пайплайн до обучения: молча обученная на битых
данных модель хуже, чем упавший этап.
"""

from __future__ import annotations

import pandas as pd

# Колонки исходного файла UCI Adult (adult.data + adult.test) в исходном порядке.
RAW_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

NUMERIC_COLUMNS = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

# Допустимые диапазоны числовых признаков: взяты из описания набора (adult.names).
RANGES = {
    "age": (17, 90),
    "fnlwgt": (1, 1_500_000),
    "education_num": (1, 16),
    "capital_gain": (0, 100_000),
    "capital_loss": (0, 5_000),
    "hours_per_week": (1, 99),
}

TARGET_VALUES = {"<=50K", ">50K"}


class SchemaError(ValueError):
    """Данные не соответствуют схеме."""


def validate_raw(frame: pd.DataFrame, target: str = "income") -> pd.DataFrame:
    """Проверяет типы, диапазоны и пропуски, возвращает копию кадра."""
    missing = [c for c in RAW_COLUMNS if c not in frame.columns]
    if missing:
        raise SchemaError(f"нет обязательных колонок: {missing}")
    if frame.empty:
        raise SchemaError("набор пуст")
    if target not in frame.columns:
        raise SchemaError(f"нет целевой колонки {target}")

    for column in NUMERIC_COLUMNS:
        series = pd.to_numeric(frame[column], errors="coerce")
        if series.isna().any():
            bad = int(series.isna().sum())
            raise SchemaError(f"{column}: {bad} нечисловых значений")
        low, high = RANGES[column]
        outside = series.between(low, high)
        if not outside.all():
            bad = int((~outside).sum())
            raise SchemaError(f"{column}: {bad} значений вне [{low}, {high}]")

    unknown_target = set(frame[target].astype(str).unique()) - TARGET_VALUES
    if unknown_target:
        raise SchemaError(f"{target}: недопустимые значения {sorted(unknown_target)}")

    if frame[target].isna().any():
        raise SchemaError(f"в целевой переменной {target} есть пропуски")

    return frame.copy()


def count_duplicates(frame: pd.DataFrame) -> int:
    """Полные дубликаты строк: их удаляет prepare, схему они не нарушают."""
    return int(frame.duplicated().sum())
