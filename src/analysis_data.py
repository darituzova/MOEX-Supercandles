"""Доступ к узким ценовым данным и строгие двухчасовые окна."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import json
from pathlib import Path
from time import perf_counter


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


@contextmanager
def timed(stage, run_dir, scope="execution", **details):
    """Сохраняем время завершённой или прерванной операции, без вложенного суммирования."""
    started = perf_counter()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        elapsed = perf_counter() - started
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        record = dict(stage=stage, seconds=elapsed, scope=scope, status=status,
                      recorded_at=datetime.now(timezone.utc).isoformat(), **details)
        with (run_dir / "timings.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{stage}: {elapsed:.2f} с ({status})")


@dataclass(frozen=True)
class WindowConfig:
    start: str = "2020-01-01"
    stop: str = "2026-10-01"
    minutes: int = 120
    step_minutes: int = 5

    def validate(self):
        if date.fromisoformat(self.start) >= date.fromisoformat(self.stop):
            raise ValueError("Начало периода должно предшествовать верхней невключительной границе.")
        if (self.minutes, self.step_minutes) != (120, 5):
            raise ValueError("В исследовании зафиксированы окно 120 минут и шаг 5 минут.")


def connect(project_dir, run_dir):
    import duckdb
    temporary = Path(run_dir) / "duckdb_temp"
    temporary.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 1,
                                "preserve_insertion_order": False})
    con.execute(f"SET temp_directory = {literal(temporary.as_posix())}")
    return con


def register_sources(con, project_dir):
    """Вызывается только при локальном запуске: открывает справочник и ценовую проекцию."""
    root = Path(project_dir)
    pattern = root / "data_clean/data/dataset=tradestats/year=*/month=*/*.parquet"
    sectors = root / "data_clean/sources/moex_sectors.parquet"
    con.read_parquet(str(pattern), hive_partitioning=True).project(
        "ticker, tradedate, tradetime, pr_close, year, month"
    ).create_view("market_prices", replace=True)
    con.read_parquet(str(sectors)).create_view("sector_source", replace=True)
    con.sql("SELECT ticker, security_name, sector, classification_date FROM sector_source").create_view(
        "sectors", replace=True)
    invalid = con.sql("""
        SELECT count(*) - count(DISTINCT ticker) + count(*) FILTER (
            WHERE ticker IS NULL OR sector IS NULL) FROM sectors
    """).fetchone()[0]
    if invalid:
        raise ValueError("Справочник содержит пропуски или неуникальный тикер.")


def window_query(source="month_prices"):
    """25 цен на отрезке [t−120 мин, t] и ровно 24 непрерывных изменения."""
    if source not in {"month_prices", "synthetic_prices"}:
        raise ValueError("Неизвестное представление цен.")
    return f"""
    WITH prices AS (
        SELECT ticker, tradedate, tradedate + tradetime AS moment,
               CAST(pr_close AS DOUBLE) AS pr_close
        FROM {source}
    ), steps AS (
        SELECT *, lag(moment) OVER w AS previous_moment,
               lag(pr_close) OVER w AS previous_price,
               min(moment) OVER (PARTITION BY ticker, tradedate) AS first_moment
        FROM prices WINDOW w AS (PARTITION BY ticker, tradedate ORDER BY moment)
    ), changes AS (
        SELECT *, moment - previous_moment = INTERVAL '5 minutes'
                       AND isfinite(pr_close) AND pr_close > 0
                       AND isfinite(previous_price) AND previous_price > 0 AS step_ok,
               pr_close - previous_price AS delta,
               (pr_close - previous_price) / nullif(previous_price, 0) AS ret
        FROM steps
    ), rolling AS (
        SELECT *, count(*) OVER full_window AS n_prices,
            min(moment) OVER full_window AS first_in_window,
            first_value(pr_close) OVER full_window AS start_price,
            count(*) FILTER (WHERE pr_close IS NULL OR NOT isfinite(pr_close)
                                   OR pr_close <= 0) OVER full_window AS bad_prices,
            count(*) FILTER (WHERE step_ok) OVER returns_window AS n_returns,
            sum(abs(delta)) FILTER (WHERE step_ok) OVER returns_window AS price_path,
            sum(ret * ret) FILTER (WHERE step_ok) OVER returns_window AS squared_returns
        FROM changes
        WINDOW full_window AS (PARTITION BY ticker, tradedate ORDER BY moment
            RANGE BETWEEN INTERVAL '120 minutes' PRECEDING AND CURRENT ROW),
        returns_window AS (PARTITION BY ticker, tradedate ORDER BY moment
            RANGE BETWEEN INTERVAL '115 minutes' PRECEDING AND CURRENT ROW)
    ), assessed AS (
        SELECT *, CASE
            WHEN moment - first_moment < INTERVAL '120 minutes' THEN 'insufficient_history'
            WHEN n_prices != 25 OR first_in_window != moment - INTERVAL '120 minutes'
                THEN 'gap_in_window'
            WHEN bad_prices > 0 THEN 'invalid_price'
            WHEN n_returns != 24 THEN 'gap_in_window'
            WHEN NOT isfinite(price_path) OR NOT isfinite(squared_returns)
                THEN 'invalid_price'
            ELSE 'ok' END AS quality_reason
        FROM rolling
    )
    SELECT ticker, tradedate, moment AS window_end,
        moment - INTERVAL '120 minutes' AS window_start, pr_close,
        n_prices, n_returns, quality_reason, quality_reason = 'ok' AS eligible,
        CASE WHEN quality_reason = 'ok' THEN
            CASE WHEN price_path = 0 THEN 0.0 ELSE
                greatest(-1.0, least(1.0, (pr_close - start_price) / price_path)) END
        END AS direction,
        CASE WHEN quality_reason = 'ok' THEN sqrt(squared_returns) END AS volatility
    FROM assessed
    """


def build_windows(con, project_dir, run_dir, config=WindowConfig()):
    """Считаем по месяцам; цена для окна никогда не заимствуется из другого дня."""
    config.validate()
    root, output = Path(project_dir), Path(run_dir)
    manifest_path = output / "windows_meta.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved["config"] != asdict(config):
            raise ValueError("Параметры отличаются от сохранённого запуска. Выберите новый RUN_ID.")
        if any(not (output / item).is_file() for item in saved["files"]):
            raise FileNotFoundError("Не все файлы сохранённого запуска доступны.")
        print("Используются сохранённые окна; массовый расчёт повторно не выполняется.")
        return saved
    windows_dir = output / "windows"
    if windows_dir.exists() and any(windows_dir.iterdir()):
        raise ValueError("Обнаружен незавершённый запуск. Выберите новый RUN_ID, файлы не удаляются.")
    windows_dir.mkdir(parents=True, exist_ok=True)
    period_start, period_stop = date.fromisoformat(config.start), date.fromisoformat(config.stop)
    files, diagnostics = [], []
    for year_dir in sorted((root / "data_clean/data/dataset=tradestats").glob("year=*")):
        year = int(year_dir.name.split("=")[1])
        for month_dir in sorted(year_dir.glob("month=*"), key=lambda p: int(p.name.split("=")[1])):
            month = int(month_dir.name.split("=")[1])
            first = date(year, month, 1)
            next_month = date(year + (month == 12), month % 12 + 1, 1)
            if first >= period_stop or next_month <= period_start:
                continue
            paths = sorted(str(p) for p in month_dir.glob("*.parquet"))
            if not paths:
                continue
            label = f"{year}-{month:02d}"
            # Вычисления ограничены одним месяцем; между месяцами нет общих торговых дней.
            with timed("Окна: чтение, расчёт и запись", output, partition=label):
                con.read_parquet(paths, hive_partitioning=False).filter(
                    f"tradedate >= DATE {literal(config.start)} AND tradedate < DATE {literal(config.stop)}"
                ).project("ticker, tradedate, tradetime, pr_close").create_view("month_input", replace=True)
                invalid = con.sql("""
                    SELECT count(*) FILTER (WHERE ticker IS NULL OR tradedate IS NULL
                        OR tradetime IS NULL OR date_part('minute', tradetime)::INT % 5 != 0
                        OR date_part('second', tradetime) != 0),
                        count(*) - count(DISTINCT (ticker, tradedate, tradetime))
                    FROM month_input
                """).fetchone()
                if any(invalid):
                    raise ValueError(f"{label}: нарушены ключи или пятиминутная сетка: {invalid}.")
                unknown = con.sql("""SELECT DISTINCT ticker FROM month_input
                    ANTI JOIN sectors USING (ticker)""").fetchall()
                if unknown:
                    raise ValueError(f"Тикеры вне отраслевого справочника: {unknown}")
                con.sql("SELECT * FROM month_input").create_view("month_prices", replace=True)
                target = windows_dir / f"windows_{label}.parquet"
                con.execute(f"COPY ({window_query()}) TO {literal(target.as_posix())} "
                            "(FORMAT PARQUET, COMPRESSION ZSTD)")
                row = con.read_parquet(str(target)).aggregate(
                    "count(*) AS observed, count(*) FILTER (WHERE eligible) AS eligible"
                ).fetchone()
                diagnostics.append(dict(month=label, observed=row[0], eligible=row[1]))
                files.append(target.relative_to(output).as_posix())
    if not files:
        raise ValueError("В заданном периоде нет доступных месячных файлов.")
    metadata = dict(schema_version=1, config=asdict(config), files=files,
                    source_project=str(root.resolve()), source="prepared tradestats",
                    source_prepared_at=None, diagnostics=diagnostics,
                    created_at=datetime.now(timezone.utc).isoformat(),
                    eligibility="25 positive finite closes, 24 exact 5-minute steps within date",
                    timestamp_assumption="source labels used unchanged; bar boundary not verified",
                    coverage_denominator="observed price timestamps, not exchange calendar")
    source_meta = root / "data_clean/meta/tradestats_meta.json"
    if source_meta.exists():
        metadata["source_prepared_at"] = json.loads(source_meta.read_text(encoding="utf-8"))["prepared_at"]
    write_json(manifest_path, metadata)
    return metadata


def open_windows(con, run_dir):
    output = Path(run_dir)
    meta = json.loads((output / "windows_meta.json").read_text(encoding="utf-8"))
    con.read_parquet([str(output / f) for f in meta["files"]]).create_view("windows", replace=True)
    return meta
