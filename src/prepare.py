"""Этап prepare: проверка исходных данных и разбиение на обучение и тест.

Целевая переменная приводится к 0/1. Пропуски workclass, occupation и
native_country закодированы в наборе символом «?» — они становятся отдельной
категорией «Unknown», а не удаляются: пропуск сам по себе информативен
(безработные и неработавшие чаще имеют доход ниже порога).

Разбиение: random — стратифицированное случайное; by_age — тест составляют
самые старшие наблюдения. Второе имитирует применение модели к новому потоку
клиентов, у которого смещено распределение возраста: на нём метрика честнее,
чем на случайном разбиении.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import CATEGORICAL_COLUMNS, validate_raw
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("prepare")

TRAIN_OUT = Path("data/processed/train.csv")
TEST_OUT = Path("data/processed/test.csv")


def clean(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Проверяет набор по схеме и приводит целевую переменную к 0/1."""
    validated = validate_raw(frame, target=target)
    cleaned = validated.drop_duplicates().copy()
    log.info("удалено полных дубликатов строк: %d", len(validated) - len(cleaned))
    for column in CATEGORICAL_COLUMNS:
        cleaned[column] = (
            cleaned[column].astype(str).str.strip().replace("?", "Unknown")
        )
    cleaned[target] = (cleaned[target].astype(str).str.strip() == ">50K").astype(int)
    log.info(
        "схема пройдена: %d строк, %d колонок, доля >50K = %.3f",
        len(cleaned),
        cleaned.shape[1],
        cleaned[target].mean(),
    )
    return cleaned


def split(
    frame: pd.DataFrame, test_size: float, strategy: str, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if strategy == "random":
        train, test = train_test_split(
            frame,
            test_size=test_size,
            random_state=seed,
            stratify=frame["income"],
        )
        return train.reset_index(drop=True), test.reset_index(drop=True)
    if strategy == "by_age":
        ordered = frame.sort_values(["age", "education_num"]).reset_index(drop=True)
        edge = int(len(ordered) * (1 - test_size))
        return ordered.iloc[:edge], ordered.iloc[edge:]
    raise ValueError(f"неизвестная стратегия разбиения: {strategy}")


def main() -> None:
    params = load_params()
    data_params = params["data"]
    target = data_params["target"]

    raw = pd.read_csv(data_params["raw"])
    cleaned = clean(raw, target)

    train, test = split(
        cleaned,
        test_size=float(data_params["test_size"]),
        strategy=str(data_params["split"]),
        seed=int(params["train"]["seed"]),
    )

    train.to_csv(ensure_parent(TRAIN_OUT), index=False)
    test.to_csv(ensure_parent(TEST_OUT), index=False)
    log.info(
        "разбиение %s: обучение %d строк (возраст %d—%d), тест %d строк "
        "(возраст %d—%d), доля >50K в тесте %.3f",
        data_params["split"],
        len(train),
        train["age"].min(),
        train["age"].max(),
        len(test),
        test["age"].min(),
        test["age"].max(),
        test[target].mean(),
    )


if __name__ == "__main__":
    main()
