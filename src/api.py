"""HTTP-интерфейс к модели: минимальный сервис на FastAPI.

Запуск локально или в Colab:  uvicorn src.api:app --port 8000
В лабораторной работе сервис не разворачивается в интернете: его поведение
проверяется тестами через TestClient, которому отдельный сервер не нужен.

Вход проверяется дважды: границы числовых полей заданы в типе запроса (Pydantic
отклоняет неверный час до обращения к модели), а состав и порядок признаков
приводит к тому, что было при обучении, тот же код, что и в пайплайне.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import MODEL_FILE, load_local, prepare_features
from src.utils import load_params

app = FastAPI(title="Adult / Census Income — предсказание дохода", version="1.0")


class Observation(BaseModel):
    """Одна запись переписи в том виде, в каком приходят исходные данные."""

    age: int = Field(ge=17, le=90)
    workclass: str = Field(min_length=1)
    education_num: int = Field(ge=1, le=16)
    marital_status: str = Field(min_length=1)
    occupation: str = Field(min_length=1)
    relationship: str = Field(min_length=1)
    race: str = Field(min_length=1)
    sex: str = Field(min_length=1)
    capital_gain: int = Field(ge=0, le=100_000)
    capital_loss: int = Field(ge=0, le=5_000)
    hours_per_week: int = Field(ge=1, le=99)
    native_country: str = Field(min_length=1)


class PredictRequest(BaseModel):
    records: list[Observation] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: list[int]
    probabilities: list[float]
    model_version: str


@lru_cache(maxsize=1)
def get_model():
    """Модель, список признаков и категории one-hot: читаются один раз на процесс."""
    return load_local()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    params = load_params()
    model, features, categories = get_model()

    frame = pd.DataFrame([record.model_dump() for record in request.records])
    x_new = prepare_features(frame, params, features, categories)
    predictions = model.predict(x_new)
    probabilities = model.predict_proba(x_new)[:, 1]
    return PredictResponse(
        predictions=[int(value) for value in predictions],
        probabilities=[round(float(value), 4) for value in probabilities],
        model_version=str(MODEL_FILE),
    )
