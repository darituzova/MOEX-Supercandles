#!/usr/bin/env python3
"""Загрузка курсов валют ЦБ РФ (USD, EUR, CNY) в формате XML.

Скрипт скачивает три XML-файла с курсами валют за указанный период
и сохраняет их в папку sources/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

# ======================================================================
# КОНСТАНТЫ
# ======================================================================

PROJECT_DIR = Path(__file__).resolve().parent
SOURCES_DIR = PROJECT_DIR / "sources"

# Период загрузки
DATE_FROM = "2020-01-01"
DATE_TILL = "2026-10-01"

# URL ЦБ для динамики курсов
CBR_URL = "https://www.cbr.ru/scripts/XML_dynamic.asp"

# Валюты: код ЦБ → имя файла
CURRENCIES = {
    "USD": "R01235",
    "EUR": "R01239",
    "CNY": "R01375",
}

# Ретраи
RETRIES = 3


# ======================================================================
# УТИЛИТЫ
# ======================================================================

def to_cbr_date(iso_date: str) -> str:
    """Преобразует YYYY-MM-DD в DD.MM.YYYY (формат ЦБ)."""
    year, month, day = iso_date.split("-")
    return f"{day}.{month}.{year}"


# ======================================================================
# ЗАГРУЗКА
# ======================================================================

def fetch_currency(code: str) -> str:
    """Скачивает XML с курсами одной валюты. Возвращает текст XML."""
    params = {
        "date_req1": to_cbr_date(DATE_FROM),
        "date_req2": to_cbr_date(DATE_TILL),
        "VAL_NM_RQ": code,
    }

    for attempt in range(1, RETRIES + 1):
        try:
            response = requests.get(CBR_URL, params=params, timeout=30)
            response.raise_for_status()
            return response.text
        except Exception as error:
            if attempt == RETRIES:
                raise
            wait = 2 ** (attempt - 1)
            print(f"  Ошибка: {error}. Повтор через {wait} сек...")
            time.sleep(wait)

    return ""


def save_xml(text: str, path: Path) -> None:
    """Сохраняет XML в файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ======================================================================
# ТОЧКА ВХОДА
# ======================================================================

def main() -> int:
    print(f"Загрузка курсов ЦБ: {DATE_FROM} — {DATE_TILL}")
    print(f"Валюты: {', '.join(CURRENCIES.keys())}")
    print()

    for name, code in CURRENCIES.items():
        print(f"Загрузка {name} (код {code})...")
        try:
            xml = fetch_currency(code)
        except Exception as error:
            print(f"  ОШИБКА: {error}", file=sys.stderr)
            return 1

        filename = f"cbr_{name.lower()}_{DATE_FROM[:4]}-{DATE_TILL[:4]}.xml"
        path = SOURCES_DIR / filename
        save_xml(xml, path)

        # Посчитать записи
        records = xml.count("<Record ")
        print(f"  → Сохранено: {path.name}")
        print(f"  → Записей: {records}")

    print("\nГотово.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        raise SystemExit(1)