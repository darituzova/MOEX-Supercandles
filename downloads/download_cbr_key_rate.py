#!/usr/bin/env python3
"""Загрузка ключевой ставки ЦБ РФ через SOAP-сервис DailyInfo.

Скрипт отправляет SOAP-запрос к ЦБ, получает XML с историей ставки
и сохраняет его в sources/ как есть.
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

CBR_SOAP_URL = "https://www.cbr.ru/DailyInfoWebServ/DailyInfo.asmx"
CBR_SOAP_ACTION = "http://web.cbr.ru/KeyRateXML"

DATE_FROM = "2020-01-01"
DATE_TILL = "2026-10-01"

RETRIES = 3

OUTPUT_FILE = SOURCES_DIR / f"cbr_key_rate_{DATE_FROM[:4]}-{DATE_TILL[:4]}.xml"


# ======================================================================
# SOAP-ЗАПРОС
# ======================================================================

def build_soap_envelope() -> str:
    """Формирует SOAP-конверт для метода KeyRateXML."""
    from_dt = f"{DATE_FROM}T00:00:00"
    till_dt = f"{DATE_TILL}T00:00:00"

    return f"""<?xml version="1.0" encoding="utf-8"?>
<soap:Envelope xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
               xmlns:xsd="http://www.w3.org/2001/XMLSchema"
               xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/">
  <soap:Body>
    <KeyRateXML xmlns="http://web.cbr.ru/">
      <fromDate>{from_dt}</fromDate>
      <ToDate>{till_dt}</ToDate>
    </KeyRateXML>
  </soap:Body>
</soap:Envelope>"""


def fetch_key_rate() -> str:
    """Отправляет SOAP-запрос и возвращает текст ответа."""
    headers = {
        "Content-Type": "text/xml; charset=utf-8",
        "SOAPAction": f'"{CBR_SOAP_ACTION}"',
    }

    envelope = build_soap_envelope()

    for attempt in range(1, RETRIES + 1):
        try:
            response = requests.post(
                CBR_SOAP_URL,
                data=envelope.encode("utf-8"),
                headers=headers,
                timeout=30,
            )
            response.raise_for_status()
            return response.text
        except Exception as error:
            if attempt == RETRIES:
                raise
            wait = 2 ** (attempt - 1)
            print(f"  Ошибка: {error}. Повтор через {wait} сек...")
            time.sleep(wait)

    return ""


# ======================================================================
# СОХРАНЕНИЕ
# ======================================================================

def save_xml(text: str, path: Path) -> None:
    """Сохраняет XML в файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ======================================================================
# ТОЧКА ВХОДА
# ======================================================================

def main() -> int:
    print(f"Загрузка ключевой ставки ЦБ: {DATE_FROM} — {DATE_TILL}")
    print(f"Файл: {OUTPUT_FILE}")
    print()

    print("Отправка SOAP-запроса...")
    try:
        soap_response = fetch_key_rate()
    except Exception as error:
        print(f"  ОШИБКА: {error}", file=sys.stderr)
        return 1

    print(f"  Ответ получен ({len(soap_response)} байт)")

    save_xml(soap_response, OUTPUT_FILE)

    kr_count = soap_response.count("<KR>")
    print(f"  → Сохранено: {OUTPUT_FILE.name}")
    print(f"  → Записей: {kr_count}")
    print()
    print("Готово.")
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