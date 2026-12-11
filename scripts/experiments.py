"""Серия экспериментов: перебор конфигураций из params.yaml через dvc repro.

Каждый прогон — отдельный запуск в MLflow. Меняется только params.yaml, код не
трогается: иначе запуски перестают быть сравнимыми.

    python scripts/experiments.py                # весь список
    python scripts/experiments.py --dry-run      # показать план
    python scripts/experiments.py --only 3 4     # только выбранные номера

Флаг -f у dvc repro существенный: DVC пропускает этап, если его входы не
изменились, и при повторе уже считавшейся конфигурации обучение не выполнится —
нового запуска в MLflow не появится.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # запуск как python scripts/experiments.py
    sys.path.insert(0, str(ROOT))

from src.utils import patch_params  # noqa: E402

PARAMS = ROOT / "params.yaml"
METRICS = ROOT / "reports" / "metrics.json"
RUN_ID = ROOT / "reports" / "run_id.txt"
SUMMARY = ROOT / "reports" / "experiments.csv"

# Не менее пяти экспериментов: разные семейства моделей и разные гиперпараметры.
GRID: list[dict] = [
    {"model": "logistic_regression", "C": 1.0},
    {"model": "logistic_regression", "C": 0.1},
    {
        "model": "random_forest",
        "n_estimators": 300,
        "max_depth": 16,
        "min_samples_leaf": 2,
    },
    {
        "model": "random_forest",
        "n_estimators": 600,
        "max_depth": 24,
        "min_samples_leaf": 1,
    },
    {
        "model": "gradient_boosting",
        "n_estimators": 300,
        "max_depth": 3,
        "min_samples_leaf": 20,
        "learning_rate": 0.1,
        "l2_regularization": 1.0,
    },
    {
        "model": "gradient_boosting",
        "n_estimators": 400,
        "max_depth": 6,
        "min_samples_leaf": 20,
        "learning_rate": 0.06,
        "l2_regularization": 1.0,
    },
    {
        "model": "gradient_boosting",
        "n_estimators": 800,
        "max_depth": 4,
        "min_samples_leaf": 10,
        "learning_rate": 0.05,
        "l2_regularization": 1.0,
    },
    {
        "model": "gradient_boosting",
        "n_estimators": 400,
        "max_depth": 6,
        "min_samples_leaf": 50,
        "learning_rate": 0.03,
        "l2_regularization": 10.0,
    },
]


def sh(*args: str, extra_env: dict[str, str] | None = None) -> str:
    env = {**os.environ, **(extra_env or {})}
    result = subprocess.run(
        args,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if result.returncode != 0:
        raise SystemExit(f"{' '.join(args)}\n{result.stdout}\n{result.stderr}")
    return (result.stdout or "") + (result.stderr or "")


def run_pipeline(variant: dict, index: int) -> tuple[dict, str, float]:
    """Переписывает params.yaml, гоняет пайплайн и возвращает метрики."""
    patch_params(PARAMS, "train", variant)

    started = time.perf_counter()
    sh(
        sys.executable,
        "-m",
        "dvc",
        "repro",
        "-f",
        "-q",
        extra_env={"MLFLOW_RUN_TAGS": f"stage=experiments,n={index}"},
    )
    seconds = round(time.perf_counter() - started, 1)

    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    run_id = RUN_ID.read_text(encoding="utf-8").strip() if RUN_ID.exists() else ""
    return metrics, run_id, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", type=int, nargs="*", default=None)
    args = parser.parse_args()

    if args.dry_run:
        for index, variant in enumerate(GRID, start=1):
            print(f"{index}. {variant}")
        return

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        print("предупреждение: MLFLOW_TRACKING_URI не задан, запуски никуда не пишутся")

    original = PARAMS.read_text(encoding="utf-8")
    rows: list[dict] = []
    try:
        for index, variant in enumerate(GRID, start=1):
            if args.only and index not in args.only:
                continue
            metrics, run_id, seconds = run_pipeline(variant, index)
            row = {
                "n": index,
                "model": variant["model"],
                "n_estimators": variant.get("n_estimators", ""),
                "max_depth": variant.get("max_depth", ""),
                "min_samples_leaf": variant.get("min_samples_leaf", ""),
                "learning_rate": variant.get("learning_rate", ""),
                "l2_regularization": variant.get("l2_regularization", ""),
                "C": variant.get("C", ""),
                "roc_auc": metrics["roc_auc"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "log_loss": metrics["log_loss"],
                "seconds": seconds,
                "run_id": run_id,
            }
            rows.append(row)
            print(
                f"{index}. {row['model']:<20} roc_auc={row['roc_auc']:.4f} "
                f"f1={row['f1']:.4f} {seconds} с run={run_id[:8]}"
            )
    finally:
        # Возвращаем params.yaml в исходное состояние и достраиваем выходы.
        # Трекинг на этом прогоне выключен: служебный пересчёт не должен
        # добавлять в эксперимент запуск без метрик.
        PARAMS.write_text(original, encoding="utf-8")
        sh(
            sys.executable,
            "-m",
            "dvc",
            "repro",
            "-q",
            extra_env={"MLFLOW_TRACKING_URI": ""},
        )

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"сводка: {SUMMARY}")


if __name__ == "__main__":
    main()
