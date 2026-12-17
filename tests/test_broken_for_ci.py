"""Намеренно сломанный тест: проверка, что CI краснеет и блокирует слияние.

Файл добавлен, чтобы показать красный прогон CI на pull request и запрет
слияния. Ожидание в тесте заведомо неверное: схема отвергает возраст 130,
поэтому проверка падает. В следующем коммите файл удаляется.
"""

from __future__ import annotations

from src.schema import validate_raw
from tests.conftest import make_raw


def test_age_above_limit_is_accepted() -> None:
    frame = make_raw(rows=5)
    frame.loc[0, "age"] = 130
    assert len(validate_raw(frame)) == 5