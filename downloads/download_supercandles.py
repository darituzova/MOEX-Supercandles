#!/usr/bin/env python3
"""Загрузка данных MOEX AlgoPack SuperCandles (tradestats/orderstats/obstats)
в партиционированное Parquet-хранилище.

В отличие от классических свечей (Ticker.candles), SuperCandles — это три
независимых набора метрик микроструктуры рынка, которые считает сама MOEX:
    - tradestats  — метрики потока сделок;
    - orderstats  — метрики потока заявок;
    - obstats     — метрики состояния стакана.

Все три набора имеют фиксированный интервал агрегации 5 минут и НЕ мержатся
в загрузчике — только по отдельности сохраняются на диск. Мерж (по ключам
ticker, tradedate, tradetime) делается позже, при анализе в Jupyter, через
DuckDB/SQL JOIN.

Хранилище: Parquet с Hive-партиционированием по (dataset, year, month),
без промежуточного .duckdb файла — DuckDB используется только как движок
записи/чтения (in-memory соединение на каждый вызов).
"""

from __future__ import annotations

# ======================================================================
# ИМПОРТЫ
# ======================================================================

import argparse
import logging
import os
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
from dotenv import load_dotenv
from moexalgo import Ticker, session
from tqdm import tqdm


# ======================================================================
# КОНСТАНТЫ
# ======================================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_DIR / "tickers.csv"
DEFAULT_DATA_DIR = PROJECT_DIR / "data"
DEFAULT_LOG_PATH = PROJECT_DIR / "download.log"
LOGGER_NAME = "supercandles"

# Три набора метрик SuperCandles. Имена совпадают с именами методов
# объекта moexalgo.Ticker (Ticker(...).tradestats(...) и т.д.).
DATASETS = ("tradestats", "orderstats", "obstats")

# Интервал агрегации SuperCandles фиксирован и не настраивается.
TIMEFRAME = "5min"

# Ограничение API AlgoPack: не более 1000 строк за один запрос.
# При 5-минутном интервале это ~2-3 полных торговых дня — берём 3 дня
# с запасом на праздники/сокращённые сессии (безопасно, как и в
# исходном загрузчике классических свечей).
CHUNK_DAYS = 3

# Ретраи с экспоненциальной задержкой (1, 2, 4 сек) — как в файлах
# преподавателя для классических свечей.
RETRIES = 3

# ПРИНЯТОЕ ДОПУЩЕНИЕ: история AlgoPack SuperCandles публично доступна
# примерно с 2015 года. Если для конкретного инструмента данные
# появляются позже, бинарный поиск (см. first_available_date) сам
# найдёт корректную дату — этот якорь используется только как нижняя
# граница поиска, а не как жёсткая дата начала. При необходимости
# скорректируйте под свои данные.
DISCOVERY_ANCHOR_DATE = date(2015, 1, 1)


# ======================================================================
# ПАРСИНГ АРГУМЕНТОВ
# ======================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Загрузка 5-минутных метрик AlgoPack SuperCandles "
            "(tradestats/orderstats/obstats) в Parquet-хранилище с "
            "Hive-партиционированием."
        )
    )
    parser.add_argument(
        "--ticker",
        default=None,
        help=(
            "Один тикер или несколько через запятую (например SBER,GAZP). "
            "Если не указан — тикеры и стартовые даты берутся из "
            f"--config (по умолчанию: {DEFAULT_CONFIG})."
        ),
    )
    parser.add_argument(
        "--start",
        default=None,
        help=(
            "Начальная дата YYYY-MM-DD. Если не указана — для каждого "
            "тикера и набора данных первая доступная дата определяется "
            "автоматически (бинарным поиском)."
        ),
    )
    parser.add_argument(
        "--end",
        default=date.today().isoformat(),
        help="Конечная дата включительно в формате YYYY-MM-DD (по умолчанию: сегодня).",
    )
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "all"),
        default="all",
        help="Какой набор SuperCandles загружать (по умолчанию: all).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Каталог Parquet-хранилища (по умолчанию: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=(
            "CSV с колонками ticker,start_date — используется, только "
            f"если --ticker не задан (по умолчанию: {DEFAULT_CONFIG})."
        ),
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=CHUNK_DAYS,
        help=f"Размер одного запроса в календарных днях (по умолчанию: {CHUNK_DAYS}).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=RETRIES,
        help=f"Количество попыток запроса (по умолчанию: {RETRIES}).",
    )
    return parser.parse_args()


# ======================================================================
# УТИЛИТЫ
# ======================================================================

def validate_iso_date(value: str, field_name: str) -> date:
    """Проверяет и парсит дату в формате YYYY-MM-DD."""
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"{field_name}: ожидалась дата YYYY-MM-DD, получено {value!r}"
        ) from error


def parse_ticker_list(value: str) -> list[str]:
    """Разбирает список тикеров через запятую, проверяет формат."""
    tickers = [item.strip().upper() for item in value.split(",") if item.strip()]
    if not tickers:
        raise ValueError("--ticker: список тикеров пуст")

    invalid = [t for t in tickers if re.fullmatch(r"[A-Z0-9._-]+", t) is None]
    if invalid:
        raise ValueError(f"Некорректные тикеры: {', '.join(invalid)}")

    # Убираем дубликаты, сохраняя порядок.
    seen: set[str] = set()
    unique_tickers = []
    for ticker in tickers:
        if ticker not in seen:
            seen.add(ticker)
            unique_tickers.append(ticker)
    return unique_tickers


def read_config(config_path: Path) -> pd.DataFrame:
    """Читает tickers.csv с колонками ticker,start_date (start_date может быть пустой)."""
    if not config_path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {config_path}")

    config = pd.read_csv(config_path, dtype=str, keep_default_na=False)
    required = {"ticker", "start_date"}
    missing = required.difference(config.columns)
    if missing:
        raise ValueError(
            f"В {config_path} отсутствуют колонки: {', '.join(sorted(missing))}"
        )

    config = config[["ticker", "start_date"]].copy()
    config["ticker"] = config["ticker"].str.strip().str.upper()
    config["start_date"] = config["start_date"].str.strip()

    if config.empty:
        raise ValueError(f"В {config_path} нет тикеров")
    if config["ticker"].eq("").any():
        raise ValueError(f"В {config_path} обнаружен пустой ticker")
    if config["ticker"].duplicated().any():
        duplicates = config.loc[config["ticker"].duplicated(), "ticker"].tolist()
        raise ValueError(f"Повторяющиеся тикеры: {', '.join(duplicates)}")

    invalid_tickers = [
        ticker
        for ticker in config["ticker"]
        if re.fullmatch(r"[A-Z0-9._-]+", ticker) is None
    ]
    if invalid_tickers:
        raise ValueError(f"Некорректные тикеры: {', '.join(invalid_tickers)}")

    for value in config.loc[config["start_date"].ne(""), "start_date"]:
        validate_iso_date(value, "start_date")

    return config


def chunk_date_range(
    start_date: date, end_date: date, chunk_days: int
) -> list[tuple[date, date]]:
    """Разбивает диапазон дат на чанки по chunk_days дней (лимит API 1000 строк)."""
    periods: list[tuple[date, date]] = []
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_date)
        periods.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return periods


def build_timestamp_series(frame: pd.DataFrame) -> pd.Series:
    """Строит единый datetime из колонок tradedate + tradetime."""
    return pd.to_datetime(
        frame["tradedate"].astype(str) + " " + frame["tradetime"].astype(str)
    )


def setup_logger(log_path: Path | None = None) -> logging.Logger:
    """Создаёт логгер для замера времени загрузки, пишущий только в файл.

    Лог предназначен исключительно для файла download.log — в консоль
    ничего не выводится (propagate=False, обработчик только файловый).
    Повторный вызов не добавляет второй FileHandler.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.FileHandler(
            log_path or DEFAULT_LOG_PATH, mode="a", encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

    return logger


def log_line(logger: logging.Logger, *fields: str) -> None:
    """Пишет одну строку лога с текущей меткой времени и полями через ' | '."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(" | ".join((timestamp, *fields)))


def format_duration(seconds: float) -> str:
    """Форматирует длительность в секундах как ЧЧ:ММ:СС."""
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# ======================================================================
# РАБОТА С API
# ======================================================================

def fetch_dataset(
    instrument: object,
    dataset_name: str,
    chunk_start: date,
    chunk_end: date,
    retries: int,
    logger: logging.Logger | None = None,
    ticker: str | None = None,
) -> pd.DataFrame:
    """Запрашивает один чанк одного набора SuperCandles с ретраями.

    Успешные запросы НЕ логируются построчно (иначе на 46 тикеров за
    несколько лет лог разрастётся до десятков тысяч строк) — логируется
    только окончательная неудача после исчерпания всех попыток (FAIL).
    logger и ticker опциональны: при вызове из бинарного поиска первой
    даты (first_available_date) они не передаются, и логирование FAIL
    там не выполняется.
    """
    method = getattr(instrument, dataset_name)
    frame = None

    for attempt in range(1, retries + 1):
        try:
            frame = method(
                start=chunk_start.isoformat(),
                end=chunk_end.isoformat(),
            )
            break
        except Exception as error:
            if attempt == retries:
                if logger is not None:
                    log_line(
                        logger,
                        "FAIL",
                        ticker,
                        dataset_name,
                        f"попытка {attempt}/{retries}",
                        "0 строк",
                        f"ошибка: {error}",
                    )
                raise
            time.sleep(2 ** (attempt - 1))

    if frame is None or frame.empty:
        return pd.DataFrame()
    return frame.copy()


def prepare_frame(frame: pd.DataFrame, ticker: str, dataset_name: str) -> pd.DataFrame:
    """Приводит сырой ответ API к виду, готовому для записи в Parquet."""
    frame = frame.copy()

    if "ticker" not in frame.columns:
        frame["ticker"] = ticker
    if "tradedate" not in frame.columns or "tradetime" not in frame.columns:
        raise RuntimeError(
            f"Неожиданный формат ответа API для {dataset_name}: "
            "отсутствуют колонки tradedate/tradetime"
        )

    # Нормализуем tradedate к строке YYYY-MM-DD, чтобы избежать
    # расхождений типов между чанками и вызовами.
    frame["tradedate"] = pd.to_datetime(frame["tradedate"]).dt.date.astype(str)

    timestamp = build_timestamp_series(frame)
    frame["dataset"] = dataset_name
    frame["year"] = timestamp.dt.year
    frame["month"] = timestamp.dt.month

    frame = (
        frame.drop_duplicates(subset=["ticker", "tradedate", "tradetime"])
        .sort_values(["tradedate", "tradetime"])
        .reset_index(drop=True)
    )
    return frame


def first_available_date(
    instrument: object,
    dataset_name: str,
    end_date: date,
    retries: int,
    chunk_days: int,
) -> date | None:
    """Бинарным поиском находит первую дату с доступными данными SuperCandles.

    В отличие от классических свечей, у SuperCandles нет режима потокового
    перебора (native-итератора), а лимит API — 1000 строк за запрос, поэтому
    нельзя просто запросить весь диапазон от 1900 года разом. Вместо этого
    ищем бинарным поиском по небольшим чанкам (chunk_days дней каждый).
    """
    low = DISCOVERY_ANCHOR_DATE
    high = end_date
    found: date | None = None

    while low <= high:
        mid = low + (high - low) // 2
        chunk_end = min(mid + timedelta(days=chunk_days - 1), end_date)
        frame = fetch_dataset(instrument, dataset_name, mid, chunk_end, retries)
        if not frame.empty:
            found = mid
            high = mid - timedelta(days=1)
        else:
            low = mid + timedelta(days=1)

    if found is None:
        return None

    # Уточняем точную дату первой строки внутри найденного чанка.
    chunk_end = min(found + timedelta(days=chunk_days - 1), end_date)
    frame = fetch_dataset(instrument, dataset_name, found, chunk_end, retries)
    if frame.empty:
        return found
    timestamp = build_timestamp_series(frame)
    return timestamp.min().date()


# ======================================================================
# РАБОТА С ХРАНИЛИЩЕМ
# ======================================================================

def last_saved_timestamp(
    dataset_name: str, ticker: str, data_dir: Path
) -> pd.Timestamp | None:
    """Возвращает максимальный сохранённый timestamp (tradedate+tradetime)
    для тикера внутри набора dataset_name, либо None, если данных ещё нет.
    """
    dataset_dir = data_dir / f"dataset={dataset_name}"
    if not dataset_dir.exists():
        return None

    pattern = (dataset_dir / "**" / "*.parquet").as_posix()
    con = duckdb.connect()
    try:
        row = con.execute(
            "SELECT max(CAST(tradedate AS VARCHAR) || ' ' || CAST(tradetime AS VARCHAR)) "
            f"FROM read_parquet('{pattern}', hive_partitioning=1) WHERE ticker = ?",
            [ticker],
        ).fetchone()
    except duckdb.Error:
        # Каталог существует, но подходящих файлов ещё нет (или пуст).
        return None
    finally:
        con.close()

    if row is None or row[0] is None:
        return None
    return pd.to_datetime(row[0])


def write_partitioned(frame: pd.DataFrame, data_dir: Path) -> None:
    """Дописывает DataFrame в Hive-партиционированное Parquet-хранилище.

    APPEND гарантирует, что существующие партиции не перезаписываются —
    новые данные добавляются отдельными файлами внутри тех же партиций.
    """
    if frame.empty:
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        con.register("frame_view", frame)
        con.execute(
            f"COPY frame_view TO '{data_dir.as_posix()}' "
            "(FORMAT PARQUET, PARTITION_BY (dataset, year, month), APPEND)"
        )
    finally:
        con.close()


# ======================================================================
# ОРКЕСТРАЦИЯ
# ======================================================================

def download_ticker(
    ticker: str,
    dataset_name: str,
    start_date: date,
    end_date: date,
    data_dir: Path,
    chunk_days: int,
    retries: int,
    instrument: object,
    logger: logging.Logger,
) -> int:
    """Загружает один набор SuperCandles для одного тикера, дописывая только
    новые строки (идемпотентно относительно уже сохранённых данных).
    """
    dataset_started_perf = time.monotonic()

    last_ts = last_saved_timestamp(dataset_name, ticker, data_dir)
    current_start = start_date

    # Начинаем с дня последней сохранённой записи, а не с начала —
    # write_partitioned ниже отфильтрует уже записанные строки по last_ts.
    if last_ts is not None:
        current_start = max(current_start, last_ts.date())

    added_total = 0

    if current_start <= end_date:
        periods = chunk_date_range(current_start, end_date, chunk_days)
        progress = tqdm(periods, desc=f"{ticker}/{dataset_name}", unit=" чанк", leave=True)

        for chunk_start, chunk_end in progress:
            frame = fetch_dataset(
                instrument, dataset_name, chunk_start, chunk_end, retries, logger, ticker
            )
            if frame.empty:
                continue

            frame = prepare_frame(frame, ticker, dataset_name)

            if last_ts is not None:
                frame = frame.loc[build_timestamp_series(frame) > last_ts]
            if frame.empty:
                continue

            write_partitioned(frame, data_dir)
            added_total += len(frame)
            last_ts = build_timestamp_series(frame).max()
            progress.set_postfix(added=added_total)

    duration = time.monotonic() - dataset_started_perf
    log_line(logger, "DONE", ticker, dataset_name, f"{added_total} строк", f"{duration:.2f} сек")

    return added_total


def resolve_tickers(args: argparse.Namespace) -> dict[str, date | None]:
    """Возвращает словарь {ticker: явная стартовая дата или None (автоопределение)}."""
    if args.ticker:
        explicit_start = (
            validate_iso_date(args.start, "--start") if args.start else None
        )
        return {ticker: explicit_start for ticker in parse_ticker_list(args.ticker)}

    config_path = args.config.expanduser().resolve()
    config = read_config(config_path)
    tickers_start: dict[str, date | None] = {}
    for _, row in config.iterrows():
        start_value = row["start_date"]
        tickers_start[row["ticker"]] = (
            validate_iso_date(start_value, "start_date") if start_value else None
        )
    return tickers_start


def main() -> int:
    args = parse_args()
    if args.chunk_days < 1:
        raise ValueError("--chunk-days должен быть не меньше 1")
    if args.retries < 1:
        raise ValueError("--retries должен быть не меньше 1")

    overall_started_perf = time.monotonic()

    end_date = validate_iso_date(args.end, "--end")
    data_dir = args.data_dir.expanduser().resolve()
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)

    load_dotenv(PROJECT_DIR / ".env")
    api_key = os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError(
            "API_KEY не найден. Добавьте его в .env рядом со скриптом "
            "или передайте через переменную окружения."
        )
    session.TOKEN = api_key

    tickers_start = resolve_tickers(args)
    data_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger()

    log_line(
        logger,
        "СТАРТ",
        f"конец={end_date}",
        f"тикеров={len(tickers_start)}",
        f"наборы={','.join(datasets)}",
    )

    failures: list[tuple[str, str]] = []
    total_rows = 0

    for ticker, explicit_start in tickers_start.items():
        try:
            instrument = Ticker(ticker)
            for dataset_name in datasets:
                start_date = explicit_start
                if start_date is None:
                    discovered = first_available_date(
                        instrument, dataset_name, end_date, args.retries, args.chunk_days
                    )
                    if discovered is None:
                        log_line(logger, "DISCOVER", ticker, dataset_name, "данные не найдены")
                        continue
                    start_date = discovered
                    log_line(
                        logger, "DISCOVER", ticker, dataset_name, f"первая дата = {start_date}"
                    )

                added = download_ticker(
                    ticker=ticker,
                    dataset_name=dataset_name,
                    start_date=start_date,
                    end_date=end_date,
                    data_dir=data_dir,
                    chunk_days=args.chunk_days,
                    retries=args.retries,
                    instrument=instrument,
                    logger=logger,
                )
                total_rows += added
        except Exception as error:
            failures.append((ticker, str(error)))
            logger.error(f"{ticker}: ОШИБКА: {error}")

    elapsed = format_duration(time.monotonic() - overall_started_perf)

    if failures:
        logger.error("Ошибки загрузки:")
        for ticker, message in failures:
            logger.error(f"  {ticker}: {message}")
        log_line(
            logger,
            "ФИНИШ",
            f"ошибок={len(failures)}",
            f"тикеров={len(tickers_start)}",
            f"строк={total_rows}",
            f"время={elapsed}",
        )
        return 1

    log_line(
        logger,
        "ФИНИШ",
        "успешно",
        f"тикеров={len(tickers_start)}",
        f"строк={total_rows}",
        f"время={elapsed}",
    )
    return 0


# ======================================================================
# ТОЧКА ВХОДА
# ======================================================================

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nЗагрузка остановлена пользователем.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        raise SystemExit(1)
