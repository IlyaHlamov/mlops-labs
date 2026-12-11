"""Подбор гиперпараметров через Optuna: каждое испытание — отдельный запуск MLflow.

Дополнительное задание ЛР2. Испытание меняет только params.yaml и вызывает
``dvc repro -f``, поэтому каждый прогон открывает свой запуск в том же
эксперименте, что и ручная серия. Теги ``stage=optuna, trial=N`` позволяют
отфильтровать испытания в интерфейсе MLflow.

    python scripts/optuna_search.py                 # число испытаний из params.yaml
    python scripts/optuna_search.py --trials 25
    python scripts/optuna_search.py --apply-best    # только закрепить лучшие параметры
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import optuna
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # запуск как python scripts/optuna_search.py
    sys.path.insert(0, str(ROOT))

from src.utils import patch_params  # noqa: E402

PARAMS = ROOT / "params.yaml"
METRICS = ROOT / "reports" / "metrics.json"
RUN_ID = ROOT / "reports" / "run_id.txt"
BEST = ROOT / "reports" / "optuna_best.json"


def sh(*args: str, extra_env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        args,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, **(extra_env or {})},
    )
    if result.returncode != 0:
        raise SystemExit(f"{' '.join(args)}\n{result.stdout}\n{result.stderr}")
    return (result.stdout or "") + (result.stderr or "")


def write_train_params(variant: dict) -> None:
    patch_params(PARAMS, "train", variant)


def objective(trial: optuna.Trial) -> float:
    variant = {
        "model": "gradient_boosting",
        "n_estimators": trial.suggest_int("n_estimators", 200, 900, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "l2_regularization": trial.suggest_float(
            "l2_regularization", 0.1, 10.0, log=True
        ),
    }
    write_train_params(variant)
    sh(
        sys.executable,
        "-m",
        "dvc",
        "repro",
        "-f",
        "-q",
        extra_env={"MLFLOW_RUN_TAGS": f"stage=optuna,trial={trial.number}"},
    )
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    run_id = RUN_ID.read_text(encoding="utf-8").strip() if RUN_ID.exists() else ""
    trial.set_user_attr("run_id", run_id)
    trial.set_user_attr("f1", metrics["f1"])
    shown = {
        key: (round(value, 4) if isinstance(value, float) else value)
        for key, value in variant.items()
        if key != "model"
    }
    print(
        f"испытание {trial.number}: roc_auc={metrics['roc_auc']:.4f} {shown}",
        flush=True,
    )
    return float(metrics["roc_auc"])


def main() -> None:
    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trials", type=int, default=int(params["mlflow"]["search_trials"])
    )
    parser.add_argument("--apply-best", action="store_true")
    args = parser.parse_args()

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        print("предупреждение: MLFLOW_TRACKING_URI не задан, запуски никуда не пишутся")

    try:
        if args.apply_best:
            best = json.loads(BEST.read_text(encoding="utf-8"))
        else:
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
            )
            study.optimize(objective, n_trials=args.trials, gc_after_trial=True)
            best = {
                "value": study.best_value,
                "params": study.best_params,
                "trials": len(study.trials),
                "best_trial": study.best_trial.number,
            }
            BEST.write_text(
                json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"лучшее значение roc_auc: {study.best_value:.4f}")
            print(f"лучшие параметры: {study.best_params}")
    finally:
        # Ставим лучшие параметры и прогоняем пайплайн заново: последний запуск
        # в MLflow должен соответствовать лучшей конфигурации — из него потом
        # регистрируется версия модели.
        write_train_params(best["params"])
        sh(
            sys.executable,
            "-m",
            "dvc",
            "repro",
            "-f",
            "-q",
            extra_env={"MLFLOW_RUN_TAGS": "stage=optuna-best"},
        )
        print("лучшие параметры закреплены в params.yaml")


if __name__ == "__main__":
    main()
