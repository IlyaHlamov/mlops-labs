"""Настройка S3-совместимого хранилища DVC из переменных окружения.

Скрипт нужен, чтобы адрес хранилища и ключи не оказались в истории команд
и в ноутбуке. Адрес и бакет уходят в .dvc/config и коммитятся, ключи — только
в .dvc/config.local (он в .gitignore).

Работает с любым S3-совместимым сервисом: Backblaze B2, DagsHub, Cloudflare R2,
MinIO. Пример для Backblaze B2:

    export DVC_S3_ENDPOINT=https://s3.us-west-004.backblazeb2.com
    export DVC_S3_BUCKET=s3://mlops-labs-data
    export DVC_S3_REGION=us-west-004
    export DVC_S3_KEY_ID=...
    export DVC_S3_APP_KEY=...
    python scripts/setup_remote.py

    python scripts/setup_remote.py --check     # проверить доступность хранилища
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def dvc(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "dvc", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=Path.cwd(),
    )
    if check and result.returncode != 0:
        raise SystemExit(f"dvc {' '.join(args)}: {result.stderr.strip()}")
    return (result.stdout or "") + (result.stderr or "")


def require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"не задана переменная окружения {name}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="только проверить доступ")
    parser.add_argument("--dry-run", action="store_true", help="показать команды")
    args = parser.parse_args()

    if args.check:
        print(dvc("status", "-c"))
        return

    endpoint = require("DVC_S3_ENDPOINT")
    bucket = require("DVC_S3_BUCKET")
    key_id = require("DVC_S3_KEY_ID")
    app_key = require("DVC_S3_APP_KEY")
    region = os.environ.get("DVC_S3_REGION", "").strip()

    commands = [
        ("remote", "add", "-d", "-f", "origin", bucket),
        ("remote", "modify", "origin", "endpointurl", endpoint),
    ]
    if region:
        commands.append(("remote", "modify", "origin", "region", region))
    for command in commands:
        print("dvc", " ".join(command))
        if not args.dry_run:
            dvc(*command)

    local = [
        ("remote", "modify", "--local", "origin", "access_key_id", key_id),
        ("remote", "modify", "--local", "origin", "secret_access_key", app_key),
    ]
    for command in local:
        print("dvc", " ".join(command[:-1]), "<скрыто>")
        if not args.dry_run:
            dvc(*command)

    if not args.dry_run:
        print()
        print("проверка доступа:")
        print(dvc("status", "-c"))


if __name__ == "__main__":
    main()
