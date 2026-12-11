"""Сравнение автоматического и ручного логирования MLflow.

Дополнительное задание ЛР2. ``mlflow.sklearn.autolog()`` записывает запуск сам:
видно, что он берёт из обучения и чего в нём не хватает по сравнению с ручным
логированием этапов ``train`` и ``evaluate``.

    python scripts/autolog_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import make_model  # noqa: E402
from src.utils import load_params  # noqa: E402

FEATURES = ROOT / "data" / "features" / "train.csv"
MANUAL = ROOT / "reports" / "metrics.json"


def main() -> None:
    params = load_params(ROOT / "params.yaml")
    train_params = params["train"]
    target = params["data"]["target"]
    experiment = params["mlflow"]["experiment"]

    frame = pd.read_csv(FEATURES)
    x_train = frame.drop(columns=[target])
    y_train = frame[target]

    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.set_tags({"stage": "autolog"})
        mlflow.sklearn.autolog()
        model = make_model(train_params)
        model.fit(x_train, y_train)

    client = mlflow.MlflowClient()
    logged = client.get_run(run.info.run_id)
    print("запуск autolog:", run.info.run_id)
    print(f"параметров записано: {len(logged.data.params)}")
    interesting = [
        key
        for key in sorted(logged.data.params)
        if key
        in (
            "max_iter",
            "max_depth",
            "learning_rate",
            "l2_regularization",
            "random_state",
        )
    ]
    print("из них параметры модели:", interesting)
    print("метрик записано:", len(logged.data.metrics), sorted(logged.data.metrics))
    print(
        "теги:",
        {k: v for k, v in logged.data.tags.items() if not k.startswith("mlflow.")},
    )
    models = client.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
    )
    print("записанных моделей:", [(m.name, m.model_uri) for m in models])
    print()
    print("почему метрик нет: autolog считает метрику только там, где её можно")
    print("получить из самого обучения (обучающий score). Качество на отложенной")
    print("выборке он не знает — его дописывает этап evaluate.")
    print()
    manual = json.loads(MANUAL.read_text(encoding="utf-8"))
    print("ручное логирование в этапе evaluate добавляет:")
    for name in sorted(manual):
        print(f"  {name} = {manual[name]}")
    print("плюс сигнатуру входа, пример данных и явный список версий окружения")


if __name__ == "__main__":
    main()
