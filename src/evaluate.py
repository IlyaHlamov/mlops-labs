"""Этап evaluate: метрики на тесте, запись metrics.json и данных для графика.

Главная метрика — ROC-AUC: она не зависит от порога, а порог решения в ЛР1
не выбирается (это задача ЛР2, где известна цена ошибок). Дополнительно
сохраняются accuracy, precision, recall и F1 при пороге 0.5, чтобы отчёт
показывал, как метрика ранжирования превращается в конкретные решения.

Если ROC-AUC ниже порога ``evaluate.min_roc_auc``, этап завершается с ошибкой:
так модель, которая хуже договорённого минимума, не попадает в сданную работу.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import tracking
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("evaluate")

FEATURES = Path("data/features/test.csv")
MODEL = Path("models/model.joblib")
METRICS_OUT = Path("reports/metrics.json")
PLOT_OUT = Path("reports/plots/roc_curve.csv")


def main() -> None:
    params = load_params()
    target = params["data"]["target"]
    min_roc_auc = float(params["evaluate"]["min_roc_auc"])
    threshold = float(params["evaluate"]["threshold"])

    bundle = joblib.load(MODEL)
    model, feature_names = bundle["model"], bundle["features"]

    frame = pd.read_csv(FEATURES)
    x_test = frame[feature_names]
    y_test = frame[target]
    y_score = model.predict_proba(x_test)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_score)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "log_loss": round(float(log_loss(y_test, y_score)), 4),
        "brier": round(float(brier_score_loss(y_test, y_score)), 4),
        "n_test": int(len(frame)),
        "positive_rate_test": round(float(y_test.mean()), 4),
    }
    ensure_parent(METRICS_OUT).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )

    fpr, tpr, _ = roc_curve(y_test, y_score)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(ensure_parent(PLOT_OUT), index=False)

    tracking.log_metrics({k: v for k, v in metrics.items() if k != "n_test"})
    tracking.end_run()
    log.info("метрики: %s", metrics)
    if metrics["roc_auc"] < min_roc_auc:
        log.error("ROC-AUC = %.4f ниже порога %.2f", metrics["roc_auc"], min_roc_auc)
        sys.exit(1)


if __name__ == "__main__":
    main()
