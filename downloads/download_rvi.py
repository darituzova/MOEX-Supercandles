#!/usr/bin/env python3
"""Загрузка дневных свечей RVI (индекс волатильности MOEX) с ISS.

Скрипт скачивает все доступные дневные свечи RVI за указанный период
и сохраняет их в один JSON-файл в папке sources/.

Особенности:
- Промежуточное сохранение каждые CHECKPOINT_EVERY страниц.
- При прерывании прогресс не теряется — можно продолжить.
- В конце все промежуточные файлы собираются в один и удаляются.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# ======================================================================
# КОНСТАНТЫ
# ======================================================================

PROJECT_DIR = Path(__file__).resolve().parent
SOURCES_DIR = PROJECT_DIR / "sources"
CHECKPOINT_DIR = SOURCES_DIR / "rvi_checkpoints"

# ISS API для свечей RVI
ISS_URL = "https://iss.moex.com/iss/engines/stock/markets/index/boards/SNDX/securities/RVI/candles.json"

# Период загрузки
DATE_FROM = "2020-01-01"
DATE_TILL = "2026-10-01"

# Дневные свечи (5-минутные RVI не публикуются MOEX)
INTERVAL = 24

# Пагинация ISS: 500 строк за один запрос
PAGE_SIZE = 500

# Чекпоинт каждые N страниц (20 × 500 = 10 000 строк)
CHECKPOINT_EVERY = 20

# Ретраи
RETRIES = 3

# Финальный файл
OUTPUT_FILE = SOURCES_DIR / f"rvi_daily_{DATE_FROM[:4]}-{DATE_TILL[:4]}.json"


# ======================================================================
# РАБОТА С API
# ======================================================================

def fetch_page(start: int) -> tuple[list[str], list[list]]:
    """Запрашивает одну страницу свечей RVI.

    Возвращает (columns, rows). Если данных больше нет — rows пустой.
    """
    params = {
        "from": DATE_FROM,
        "till": DATE_TILL,
        "interval": INTERVAL,
        "start": start,
    }

    for attempt in range(1, RETRIES + 1):
        try:
            response = requests.get(ISS_URL, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()["candles"]
            return payload["columns"], payload["data"]
        except Exception as error:
            if attempt == RETRIES:
                raise
            wait = 2 ** (attempt - 1)
            print(f"  Ошибка: {error}. Повтор через {wait} сек...")
            time.sleep(wait)


# ======================================================================
# ЧЕКПОИНТЫ
# ======================================================================

def save_checkpoint(rows: list[list], columns: list[str], number: int) -> Path:
    """Сохраняет промежуточный чанк в отдельный JSON-файл."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / f"part_{number:05d}.json"

    records = [dict(zip(columns, row)) for row in rows]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"  → Чекпоинт #{number}: {len(records)} строк → {path.name}")
    return path


def collect_checkpoints() -> pd.DataFrame | None:
    """Собирает все промежуточные файлы в один DataFrame.

    Если чекпоинтов нет — возвращает None.
    """
    if not CHECKPOINT_DIR.exists():
        return None

    parts = sorted(CHECKPOINT_DIR.glob("part_*.json"))
    if not parts:
        return None

    print(f"\nСборка {len(parts)} чекпоинтов...")
    frames = []
    for p in parts:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        frames.append(pd.DataFrame(data))

    df = pd.concat(frames, ignore_index=True)
    df["begin"] = pd.to_datetime(df["begin"])
    df["end"] = pd.to_datetime(df["end"])
    df = df.drop_duplicates(subset=["begin"]).sort_values("begin").reset_index(drop=True)
    return df


def cleanup_checkpoints() -> None:
    """Удаляет папку с промежуточными файлами."""
    if not CHECKPOINT_DIR.exists():
        return

    for path in CHECKPOINT_DIR.glob("part_*.json"):
        path.unlink()

    try:
        CHECKPOINT_DIR.rmdir()
        print(f"  → Папка чекпоинтов удалена: {CHECKPOINT_DIR}")
    except OSError:
        print(f"  → Папка чекпоинтов не пуста, оставлена: {CHECKPOINT_DIR}")


# ======================================================================
# ОСНОВНОЙ ЦИКЛ
# ======================================================================

def download_all() -> pd.DataFrame:
    """Скачивает все страницы RVI с промежуточным сохранением."""
    all_rows: list[list] = []
    columns: list[str] = []
    start = 0
    page_count = 0
    checkpoint_number = 0

    while True:
        cols, rows = fetch_page(start)
        if not columns:
            columns = cols

        if not rows:
            break

        all_rows.extend(rows)
        page_count += 1
        print(f"  Скачано: {len(all_rows)} строк")
        start += PAGE_SIZE

        if page_count % CHECKPOINT_EVERY == 0:
            checkpoint_number += 1
            save_checkpoint(all_rows, columns, checkpoint_number)
            all_rows.clear()

    if all_rows:
        checkpoint_number += 1
        save_checkpoint(all_rows, columns, checkpoint_number)

    return pd.DataFrame(columns=columns)


# ======================================================================
# СОХРАНЕНИЕ ФИНАЛЬНОГО ФАЙЛА
# ======================================================================

def save(df: pd.DataFrame, output_file: Path) -> None:
    """Сохраняет итоговый DataFrame в JSON."""
    if df.empty:
        print("Нет данных для сохранения.")
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Преобразуем datetime в строки для JSON
    df = df.copy()
    df["begin"] = df["begin"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["end"] = df["end"].dt.strftime("%Y-%m-%d %H:%M:%S")

    records = df.to_dict(orient="records")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\nСохранено: {output_file}")
    print(f"Строк: {len(df)}")
    print(f"Период: {df['begin'].min()} — {df['begin'].max()}")


# ======================================================================
# ТОЧКА ВХОДА
# ======================================================================

def main() -> int:
    print(f"Загрузка RVI: {DATE_FROM} — {DATE_TILL}, интервал {INTERVAL}")
    print(f"Файл: {OUTPUT_FILE}")
    print(f"Чекпоинты: каждые {CHECKPOINT_EVERY * PAGE_SIZE} строк в {CHECKPOINT_DIR}")
    print()

    # Проверяем, есть ли уже чекпоинты от предыдущего запуска
    existing = collect_checkpoints()
    if existing is not None:
        print(f"Найдены чекпоинты: {len(existing)} строк. Продолжаю с них...")
        save(existing, OUTPUT_FILE)
        cleanup_checkpoints()
        print("\nГотово (собрано из существующих чекпоинтов).")
        return 0

    df = download_all()

    result = collect_checkpoints()
    if result is None:
        print("Чекпоинтов не найдено.")
        return 1

    save(result, OUTPUT_FILE)
    cleanup_checkpoints()

    print("\nГотово.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.", file=sys.stderr)
        print(f"Прогресс сохранён в: {CHECKPOINT_DIR}", file=sys.stderr)
        print("Запусти скрипт снова — продолжит с этих чекпоинтов.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        raise SystemExit(1)