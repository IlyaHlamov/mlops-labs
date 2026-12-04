"""Необязательное отслеживание экспериментов в MLflow.

Если переменная MLFLOW_TRACKING_URI не задана, все функции ничего не делают:
пайплайн обязан отрабатывать и без сервера MLflow, иначе ``dvc repro`` перестаёт
быть воспроизводимым на чужой машине. Адрес сервера DagsHub подставляется в
ноутбуке, а не хранится в коде.
"""

from __future__ import annotations

import os
from typing import Any

_ACTIVE = False


def start_run(experiment: str, params: dict[str, Any]) -> None:
    """Открывает запуск MLflow, если задан адрес сервера."""
    global _ACTIVE
    _ACTIVE = False
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    import mlflow

    mlflow.set_experiment(experiment)
    mlflow.start_run()
    mlflow.log_params({k: str(v) for k, v in params.items()})
    _ACTIVE = True


def log_metrics(metrics: dict[str, float]) -> None:
    if not _ACTIVE:
        return
    import mlflow

    mlflow.log_metrics(metrics)


def log_model(model: Any, feature_names: list[str], sample) -> None:
    if not _ACTIVE:
        return
    import mlflow.sklearn

    mlflow.sklearn.log_model(model, name="model", input_example=sample)


def end_run() -> None:
    global _ACTIVE
    if not _ACTIVE:
        return
    import mlflow

    mlflow.end_run()
    _ACTIVE = False
