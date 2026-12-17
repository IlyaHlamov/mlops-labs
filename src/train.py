"""Этап train: обучение модели на подготовленных признаках.

Модель выбирается параметром ``train.model``, поэтому сравнение вариантов
(базовая линейная модель, случайный лес, градиентный бустинг) не требует
правки кода — только изменения params.yaml и повторного ``dvc repro``.

Если задана переменная MLFLOW_TRACKING_URI, этап дополнительно открывает запуск
в MLflow и пишет туда параметры и саму модель. Метрики допишет этап evaluate.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import tracking
from src.featurize import load_categories
from src.utils import ensure_parent, get_logger, load_params, set_seed

log = get_logger("train")

FEATURES = Path("data/features/train.csv")
MODEL_OUT = Path("models/model.joblib")


def make_model(train_params: dict):
    """Собирает модель по имени из params.yaml. Гиперпараметры — оттуда же."""
    name = train_params["model"]
    seed = int(train_params["seed"])
    n_estimators = int(train_params["n_estimators"])
    max_depth = int(train_params["max_depth"])
    min_samples_leaf = int(train_params["min_samples_leaf"])
    learning_rate = float(train_params["learning_rate"])

    if name == "logistic_regression":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=float(train_params["C"]),
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "gradient_boosting":
        # Гистограммный вариант бустинга: на табличных данных обучается
        # в десятки раз быстрее классического, качество то же.
        return HistGradientBoostingClassifier(
            max_iter=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=float(train_params["l2_regularization"]),
            early_stopping=False,
            random_state=seed,
        )
    raise ValueError(f"неизвестная модель: {name}")


def main() -> None:
    params = load_params()
    train_params = params["train"]
    target = params["data"]["target"]
    set_seed(int(train_params["seed"]))

    frame = pd.read_csv(FEATURES)
    x_train = frame.drop(columns=[target])
    y_train = frame[target]

    tracking.start_run(
        params["mlflow"]["experiment"],
        {
            "model": train_params["model"],
            "n_estimators": train_params["n_estimators"],
            "max_depth": train_params["max_depth"],
            "min_samples_leaf": train_params["min_samples_leaf"],
            "learning_rate": train_params["learning_rate"],
            "l2_regularization": train_params["l2_regularization"],
            "C": train_params["C"],
            "seed": train_params["seed"],
            "split": params["data"]["split"],
            "target": target,
            "n_train": len(frame),
            "n_features": x_train.shape[1],
        },
    )

    model = make_model(train_params)
    model.fit(x_train, y_train)

    bundle = {
        "model": model,
        "features": list(x_train.columns),
        "model_name": train_params["model"],
        # Категории one-hot, зафиксированные на обучающей части: без них
        # предсказание закодировало бы строку другим набором колонок.
        "categories": load_categories(),
    }
    joblib.dump(bundle, ensure_parent(MODEL_OUT))
    tracking.log_model(model, list(x_train.columns), x_train.head(50))

    log.info(
        "обучено: %s на %d строках, %d признаков -> %s",
        train_params["model"],
        len(frame),
        x_train.shape[1],
        MODEL_OUT,
    )


if __name__ == "__main__":
    main()
