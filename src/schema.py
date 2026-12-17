"""Схема исходных данных Adult / Census Income и её проверка средствами Pandera.

Pandera описывает ожидания от таблицы декларативно: колонка, тип, диапазон,
обязательность. Нарушение схемы — это ошибка данных, а не кода, и она должна
обнаруживаться на входе пайплайна, а не в метрике на выходе. Поэтому проверка
стоит в начале этапа prepare: испорченная выгрузка останавливает пайплайн до
обучения.

Текст ошибки перечисляет все нарушения сразу (lazy=True): какая колонка, какая
проверка, какое значение и в какой строке.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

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

# Пропуск в категориальных колонках исходного файла закодирован символом «?».
MISSING = "?"

# Допустимые значения категориальных колонок — ровно те, что встречаются
# в исходном наборе UCI Adult вместе с кодом пропуска.
CATEGORY_VALUES: dict[str, list[str]] = {
    "workclass": [
        "?",
        "Federal-gov",
        "Local-gov",
        "Never-worked",
        "Private",
        "Self-emp-inc",
        "Self-emp-not-inc",
        "State-gov",
        "Without-pay",
    ],
    "education": [
        "10th",
        "11th",
        "12th",
        "1st-4th",
        "5th-6th",
        "7th-8th",
        "9th",
        "Assoc-acdm",
        "Assoc-voc",
        "Bachelors",
        "Doctorate",
        "HS-grad",
        "Masters",
        "Preschool",
        "Prof-school",
        "Some-college",
    ],
    "marital_status": [
        "Divorced",
        "Married-AF-spouse",
        "Married-civ-spouse",
        "Married-spouse-absent",
        "Never-married",
        "Separated",
        "Widowed",
    ],
    "occupation": [
        "?",
        "Adm-clerical",
        "Armed-Forces",
        "Craft-repair",
        "Exec-managerial",
        "Farming-fishing",
        "Handlers-cleaners",
        "Machine-op-inspct",
        "Other-service",
        "Priv-house-serv",
        "Prof-specialty",
        "Protective-serv",
        "Sales",
        "Tech-support",
        "Transport-moving",
    ],
    "relationship": [
        "Husband",
        "Not-in-family",
        "Other-relative",
        "Own-child",
        "Unmarried",
        "Wife",
    ],
    "race": [
        "Amer-Indian-Eskimo",
        "Asian-Pac-Islander",
        "Black",
        "Other",
        "White",
    ],
    "sex": ["Female", "Male"],
    "native_country": [
        "?",
        "Cambodia",
        "Canada",
        "China",
        "Columbia",
        "Cuba",
        "Dominican-Republic",
        "Ecuador",
        "El-Salvador",
        "England",
        "France",
        "Germany",
        "Greece",
        "Guatemala",
        "Haiti",
        "Holand-Netherlands",
        "Honduras",
        "Hong",
        "Hungary",
        "India",
        "Iran",
        "Ireland",
        "Italy",
        "Jamaica",
        "Japan",
        "Laos",
        "Mexico",
        "Nicaragua",
        "Outlying-US(Guam-USVI-etc)",
        "Peru",
        "Philippines",
        "Poland",
        "Portugal",
        "Puerto-Rico",
        "Scotland",
        "South",
        "Taiwan",
        "Thailand",
        "Trinadad&Tobago",
        "United-States",
        "Vietnam",
        "Yugoslavia",
    ],
}


def _numeric_column(name: str) -> Column:
    low, high = RANGES[name]
    return Column(int, Check.in_range(low, high), nullable=False)


def _categorical_column(name: str) -> Column:
    return Column(str, Check.isin(CATEGORY_VALUES[name]), nullable=False)


RAW_SCHEMA = DataFrameSchema(
    {
        "age": _numeric_column("age"),
        "workclass": _categorical_column("workclass"),
        "fnlwgt": _numeric_column("fnlwgt"),
        "education": _categorical_column("education"),
        "education_num": _numeric_column("education_num"),
        "marital_status": _categorical_column("marital_status"),
        "occupation": _categorical_column("occupation"),
        "relationship": _categorical_column("relationship"),
        "race": _categorical_column("race"),
        "sex": _categorical_column("sex"),
        "capital_gain": _numeric_column("capital_gain"),
        "capital_loss": _numeric_column("capital_loss"),
        "hours_per_week": _numeric_column("hours_per_week"),
        "native_country": _categorical_column("native_country"),
        "income": Column(str, Check.isin(sorted(TARGET_VALUES)), nullable=False),
    },
    strict=False,  # лишние колонки допустимы
    coerce=True,  # типы приводятся, если это возможно без потерь
    name="raw_adult",
)


class SchemaError(ValueError):
    """Данные не соответствуют схеме (оставлено для обратной совместимости)."""


def validate_raw(frame: pd.DataFrame, target: str = "income") -> pd.DataFrame:
    """Проверяет таблицу целиком и собирает все нарушения, а не первое.

    Параметр target оставлен для совместимости вызовов: целевая колонка входит
    в схему, поэтому её отсутствие Pandera тоже сообщит как нарушение.
    """
    return RAW_SCHEMA.validate(frame, lazy=True)


def violation_table(frame: pd.DataFrame, target: str = "income") -> pd.DataFrame:
    """Таблица нарушений схемы: колонка, проверка, значение, строка.

    Пустая таблица означает, что данные в порядке. Функция нужна отчёту и тестам:
    на испорченной выгрузке видно все нарушения сразу, а не только первое.
    """
    try:
        validate_raw(frame, target=target)
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases
        columns = [
            c for c in ("column", "check", "failure_case", "index") if c in cases
        ]
        return cases[columns].reset_index(drop=True)
    return pd.DataFrame(columns=["column", "check", "failure_case", "index"])


def count_duplicates(frame: pd.DataFrame) -> int:
    """Полные дубликаты строк: их удаляет prepare, схему они не нарушают."""
    return int(frame.duplicated().sum())
