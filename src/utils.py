"""Общие вспомогательные функции: параметры, журналирование, фиксация случайности."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PARAMS_PATH = Path("params.yaml")


def load_params(path: Path | str = PARAMS_PATH) -> dict[str, Any]:
    """Читает params.yaml. safe_load не исполняет произвольные теги YAML."""
    text = Path(path).read_text(encoding="utf-8")
    params = yaml.safe_load(text)
    if not isinstance(params, dict):
        raise TypeError(f"{path}: ожидался словарь параметров")
    return params


def set_seed(seed: int) -> np.random.Generator:
    """Фиксирует случайность и возвращает генератор NumPy для явной передачи.

    Глобальное состояние np.random не используется: современный способ —
    создать генератор и передавать его туда, где нужна случайность.
    """
    random.seed(seed)
    return np.random.default_rng(seed)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-16s %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def ensure_parent(path: Path) -> Path:
    """Создаёт каталог для файла, если его нет, и возвращает путь."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def patch_params(
    path: Path | str, section: str, values: dict[str, object]
) -> dict[str, Any]:
    """Меняет значения ключей одной секции params.yaml.

    Файл правится построчно, а не перезаписывается через yaml.safe_dump: так
    сохраняются комментарии и порядок ключей — params.yaml остаётся читаемым
    документом, а не машинным дампом.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    inside = False
    changed: dict[str, Any] = {}

    for index, line in enumerate(lines):
        stripped = line.strip()
        if line[:1] not in (" ", "\t") and stripped.endswith(":"):
            inside = stripped[:-1] == section
        elif inside and stripped and not stripped.startswith("#") and ":" in stripped:
            key = stripped.split(":", 1)[0].strip()
            if key in values:
                comment = f"  # {line.split('#', 1)[1].strip()}" if "#" in line else ""
                indent = line[: len(line) - len(line.lstrip())]
                lines[index] = f"{indent}{key}: {values[key]}{comment}\n"
                changed[key] = values[key]

    path.write_text("".join(lines), encoding="utf-8")
    missing = set(values) - set(changed)
    if missing:
        raise KeyError(f"{path}: в секции {section} нет ключей {sorted(missing)}")
    return changed
