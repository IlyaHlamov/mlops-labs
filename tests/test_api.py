"""Проверки HTTP-интерфейса.

Сервер не запускается: TestClient вызывает приложение напрямую.
Тесты пропускаются, если модель ещё не обучена (например, в CI-задании checks,
которое не тянет данные), — так проверки остаются зелёными на чистой машине.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.predict import MODEL_FILE

pytestmark = pytest.mark.skipif(
    not MODEL_FILE.exists(), reason="модель не обучена: сначала dvc repro"
)

client = TestClient(app)

RECORD = {
    "age": 39,
    "workclass": "State-gov",
    "education_num": 13,
    "marital_status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital_gain": 2174,
    "capital_loss": 0,
    "hours_per_week": 40,
    "native_country": "United-States",
}


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_one_number_per_record() -> None:
    response = client.post("/predict", json={"records": [RECORD, RECORD]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 2
    assert len(body["probabilities"]) == 2
    assert set(body["predictions"]) <= {0, 1}
    assert all(0.0 <= probability <= 1.0 for probability in body["probabilities"])
    assert body["model_version"] == str(MODEL_FILE)


def test_invalid_age_is_rejected() -> None:
    response = client.post("/predict", json={"records": [{**RECORD, "age": 130}]})
    assert response.status_code == 422


def test_missing_field_is_rejected() -> None:
    bad = dict(RECORD)
    del bad["workclass"]
    response = client.post("/predict", json={"records": [bad]})
    assert response.status_code == 422


def test_empty_records_are_rejected() -> None:
    response = client.post("/predict", json={"records": []})
    assert response.status_code == 422
