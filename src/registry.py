"""Реестр моделей MLflow: регистрация кандидата и продвижение в champion.

    python -m src.registry register     # версия из последнего запуска -> challenger
    python -m src.registry promote      # challenger лучше champion -> меняем алиас
    python -m src.registry show         # что сейчас в реестре

Алиас champion указывает на версию, которую использует пакетное предсказание;
challenger — на кандидата, который ещё не прошёл сравнение. Продвижение — не
ручное решение, а правило: кандидат становится champion, только если его метрика
лучше. То же правило применяется при автоматическом переобучении в ЛР4.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils import get_logger, load_params

log = get_logger("registry")

RUN_ID_FILE = Path("reports/run_id.txt")
MODEL_URI_FILE = Path("reports/model_uri.txt")


def _client():
    from mlflow import MlflowClient

    return MlflowClient()


def _metric(client, version, name: str) -> float | None:
    run = client.get_run(version.run_id)
    return run.data.metrics.get(name)


def register(model_name: str) -> str:
    """Создаёт версию модели из последнего запуска и ставит алиас challenger."""
    import mlflow

    if MODEL_URI_FILE.exists():
        model_uri = MODEL_URI_FILE.read_text(encoding="utf-8").strip()
    else:
        run_id = RUN_ID_FILE.read_text(encoding="utf-8").strip()
        model_uri = f"runs:/{run_id}/model"

    version = mlflow.register_model(model_uri, model_name)
    _client().set_registered_model_alias(model_name, "challenger", version.version)
    log.info("зарегистрирована версия %s, алиас challenger", version.version)
    return version.version


def promote(model_name: str, metric: str, greater_is_better: bool = True) -> bool:
    """Переставляет алиас champion, если challenger лучше по метрике."""
    client = _client()
    challenger = client.get_model_version_by_alias(model_name, "challenger")
    new_value = _metric(client, challenger, metric)

    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
    except Exception:
        champion = None

    if champion is None:
        client.set_registered_model_alias(model_name, "champion", challenger.version)
        log.info(
            "champion не был задан: версия %s становится champion", challenger.version
        )
        return True

    old_value = _metric(client, champion, metric)
    better = new_value > old_value if greater_is_better else new_value < old_value
    log.info(
        "%s: challenger v%s = %.4f, champion v%s = %.4f -> %s",
        metric,
        challenger.version,
        new_value,
        champion.version,
        old_value,
        "продвигаем" if better else "оставляем прежнего",
    )
    if better:
        client.set_registered_model_alias(model_name, "champion", challenger.version)
    return better


def show(model_name: str, metric: str) -> None:
    """Печатает состояние реестра: алиасы, версии, метрику и модель."""
    client = _client()
    for alias in ("champion", "challenger"):
        try:
            version = client.get_model_version_by_alias(model_name, alias)
        except Exception:
            log.info("%s: не задан", alias)
            continue
        run = client.get_run(version.run_id)
        log.info(
            "%s: v%s, %s = %s, модель %s",
            alias,
            version.version,
            metric,
            run.data.metrics.get(metric),
            run.data.params.get("model"),
        )


def main() -> None:
    params = load_params()["mlflow"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "promote", "show"])
    parser.add_argument("--model-name", default=params["model_name"])
    parser.add_argument("--metric", default=params["primary_metric"])
    args = parser.parse_args()

    greater_is_better = bool(params.get("greater_is_better", True))
    if args.action == "register":
        register(args.model_name)
    elif args.action == "promote":
        promote(args.model_name, args.metric, greater_is_better)
    else:
        show(args.model_name, args.metric)


if __name__ == "__main__":
    main()
