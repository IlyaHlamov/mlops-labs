"""Пакетное предсказание для новой порции данных.

    python -m src.predict --input data/stream/new.csv --output reports/predictions.csv
    python -m src.predict --input ... --from-registry champion

Источник модели: локальный файл models/model.joblib (по умолчанию) или версия
из реестра MLflow по алиасу. Признаки строятся тем же кодом, что и в пайплайне
(src.featurize.build), с категориями one-hot, зафиксированными на обучении, —
иначе колонки на входе модели разошлись бы с теми, на которых она училась.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.featurize import build, load_categories
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("predict")

MODEL_FILE = Path("models/model.joblib")


def load_local() -> tuple:
    """Возвращает модель, список признаков и категории one-hot из локального файла."""
    bundle = joblib.load(MODEL_FILE)
    categories = bundle.get("categories")
    if categories is None:
        categories = load_categories()
    return bundle["model"], list(bundle["features"]), categories


def load_from_registry(model_name: str, alias: str) -> tuple:
    """Забирает версию модели из реестра MLflow по алиасу."""
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    features = list(getattr(model, "feature_names_in_", []))
    if not features:
        raise ValueError(
            "модель из реестра не сохранила имена признаков: "
            "нужна модель, обученная на DataFrame"
        )
    return model, features, load_categories()


def prepare_features(
    frame: pd.DataFrame, params: dict, features: list[str], categories: dict
) -> pd.DataFrame:
    """Строит матрицу признаков тем же кодом, что и этап featurize."""
    built, _ = build(
        frame,
        target=params["data"]["target"],
        drop=list(params["data"]["drop"]),
        categories=categories,
        min_freq=float(params["featurize"]["min_category_freq"]),
        cat_columns=list(params["featurize"]["categorical"]),
    )
    built = built.drop(columns=[params["data"]["target"]], errors="ignore")
    return built.reindex(columns=features)


def predict_frame(
    frame: pd.DataFrame, params: dict, model, features: list[str], categories: dict
) -> pd.DataFrame:
    """Возвращает предсказание и вероятность положительного класса для каждой строки."""
    x_new = prepare_features(frame, params, features, categories)
    result = pd.DataFrame(index=frame.index)
    for column in ("age", "hours_per_week"):
        if column in frame.columns:
            result[column] = frame[column]
    result["prediction"] = model.predict(x_new)
    if hasattr(model, "predict_proba"):
        result["probability"] = model.predict_proba(x_new)[:, 1].round(4)
    return result


def main() -> None:
    params = load_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument("--from-registry", default=None, help="алиас модели в реестре")
    args = parser.parse_args()

    if args.from_registry:
        model, features, categories = load_from_registry(
            params["mlflow"]["model_name"], args.from_registry
        )
        source = f"реестр, алиас {args.from_registry}"
    else:
        model, features, categories = load_local()
        source = str(MODEL_FILE)

    frame = pd.read_csv(args.input)
    result = predict_frame(frame, params, model, features, categories)
    result.to_csv(ensure_parent(args.output), index=False)
    log.info("модель: %s; предсказано %d строк -> %s", source, len(result), args.output)


if __name__ == "__main__":
    main()
