"""Сборка единого CSV набора Adult из архива UCI.

Скрипт нужен один раз на машину: он скачивает архив UCI (id=2), склеивает
adult.data и adult.test и пишет data/external/adult.csv. Файл лежит вне Git и
вне DVC: под версионный контроль попадает уже срез, который делает src/ingest,
а исходный архив восстанавливается этим скриптом в любой момент.

    python scripts/download_data.py
    python scripts/download_data.py --from-zip adult.zip   # без сети
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schema import RAW_COLUMNS  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
OUT = Path("data/external/adult.csv")


def read_member(archive: zipfile.ZipFile, name: str, skiprows: int) -> pd.DataFrame:
    with archive.open(name) as handle:
        frame = pd.read_csv(
            io.TextIOWrapper(handle, encoding="utf-8"),
            header=None,
            names=RAW_COLUMNS,
            skipinitialspace=True,
            skiprows=skiprows,
        )
    # В adult.test целевые значения записаны с точкой на конце: «>50K.».
    frame["income"] = frame["income"].astype(str).str.strip().str.rstrip(".")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-zip", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    if args.from_zip is not None:
        payload = args.from_zip.read_bytes()
    else:
        print(f"скачивание {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response:
            payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        train_name = next(n for n in names if n.endswith("adult.data"))
        test_name = next(n for n in names if n.endswith("adult.test"))
        train = read_member(archive, train_name, skiprows=0)
        test = read_member(archive, test_name, skiprows=1)

    frame = pd.concat([train, test], ignore_index=True)
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].astype(str).str.strip()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(
        f"готово: {args.out} — {len(frame)} строк, "
        f"доля >50K = {(frame['income'] == '>50K').mean():.3f}"
    )


if __name__ == "__main__":
    main()
