"""Имитация выгрузки данных из источника.

В промышленном проекте на этом месте был бы запрос к базе или обращение к API.
Здесь из полного набора Adult берётся срез по возрасту: так получаются две версии
данных, между которыми можно переключаться средствами DVC. Версия v1 — клиенты
до 45 лет включительно, версия v2 — весь набор. Тот же срез по возрасту задаёт
поток со смещённым распределением для ЛР4.

    python -m src.ingest                       # граница из params.yaml
    python -m src.ingest --max-age 90          # вся выборка, версия v2
    python -m src.ingest --min-age 46          # только старшая часть, поток ЛР4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils import ensure_parent, get_logger, load_params

log = get_logger("ingest")


def main() -> None:
    params = load_params()
    ingest = params["ingest"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-age", type=int, default=ingest["max_age"])
    parser.add_argument("--min-age", type=int, default=None)
    parser.add_argument("--source", type=Path, default=Path(ingest["source"]))
    parser.add_argument("--out", type=Path, default=Path(params["data"]["raw"]))
    args = parser.parse_args()

    source = pd.read_csv(args.source)
    age = source["age"]
    sliced = source[age <= args.max_age]
    if args.min_age is not None:
        sliced = sliced[age >= args.min_age]
    if sliced.empty:
        raise ValueError(f"нет записей в возрасте до {args.max_age} лет включительно")

    sliced.to_csv(ensure_parent(args.out), index=False)
    log.info(
        "выгрузка %s—%d лет: %d строк -> %s",
        args.min_age or "17",
        args.max_age,
        len(sliced),
        args.out,
    )


if __name__ == "__main__":
    main()
