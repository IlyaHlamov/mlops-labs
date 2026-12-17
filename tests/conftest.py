"""Общие заготовки тестов: маленькие кадры в формате Adult."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

TARGET = "income"


def make_raw(rows: int = 40, seed: int = 0) -> pd.DataFrame:
    """Минимальный корректный набор в формате исходного CSV Adult."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 60, rows),
            "workclass": rng.choice(["Private", "State-gov"], rows),
            "fnlwgt": rng.integers(10_000, 400_000, rows),
            "education": rng.choice(["Bachelors", "HS-grad"], rows),
            "education_num": rng.integers(1, 16, rows),
            "marital_status": rng.choice(["Never-married", "Married-civ-spouse"], rows),
            "occupation": rng.choice(["Tech-support", "Sales"], rows),
            "relationship": rng.choice(["Not-in-family", "Husband"], rows),
            "race": rng.choice(["White", "Black"], rows),
            "sex": rng.choice(["Male", "Female"], rows),
            "capital_gain": rng.integers(0, 10_000, rows),
            "capital_loss": rng.integers(0, 2_000, rows),
            "hours_per_week": rng.integers(10, 60, rows),
            "native_country": rng.choice(["United-States", "Mexico"], rows),
            "income": rng.choice(["<=50K", ">50K"], rows),
        }
    )


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def processed_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    from src.prepare import clean

    return clean(raw_frame, TARGET)
