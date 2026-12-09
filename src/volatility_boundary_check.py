"""Чувствительность уровней V к способу и периоду выбора общих границ."""
from contextlib import redirect_stdout
from io import StringIO
from math import isfinite
from pathlib import Path

import pandas as pd

from analysis_data import literal
import statistical as st


def _predicate(start, stop):
    return (f"eligible AND window_start >= TIMESTAMP {literal(start)} "
            f"AND window_end < TIMESTAMP {literal(stop)}")


def _weighted_quantiles(con, start, stop):
    """Обратная эмпирическая функция распределения; суммарный вес каждой акции одинаков."""
    predicate = _predicate(start, stop)
    row = con.sql(f"""
        WITH totals AS (
            SELECT ticker, count(*) AS n FROM windows WHERE {predicate} GROUP BY ticker
        ), weights AS (
            SELECT w.volatility, sum(1.0 / t.n) AS weight
            FROM windows w JOIN totals t USING(ticker)
            WHERE {predicate} GROUP BY w.volatility
        ), cumulative AS (
            SELECT volatility, sum(weight) OVER (
                ORDER BY volatility ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_weight,
                sum(weight) OVER () AS total_weight
            FROM weights
        )
        SELECT min(volatility) FILTER(WHERE cumulative_weight >= 0.33 * total_weight) AS lower_bound,
               min(volatility) FILTER(WHERE cumulative_weight >= 0.67 * total_weight) AS upper_bound
        FROM cumulative
    """).df().iloc[0].to_dict()
    if any(v is None or not isfinite(float(v)) for v in row.values()):
        raise ValueError(f"Нет пригодных окон для калибровки {start} — {stop}")
    bounds = float(row["lower_bound"]), float(row["upper_bound"])
    if not 0 <= bounds[0] < bounds[1]:
        raise ValueError("Квантили не задают три различных диапазона V")
    return bounds


def _state(bounds):
    low, high = (float(v) for v in bounds)
    if not (isfinite(low) and isfinite(high) and 0 <= low < high):
        raise ValueError("Некорректные границы V")
    return f"CASE WHEN volatility < {low!r} THEN 0 WHEN volatility < {high!r} THEN 1 ELSE 2 END"


def _measure(con, start, stop, bounds, main_bounds, q2023_bounds):
    candidate, main, reference = map(_state, (bounds, main_bounds, q2023_bounds))
    return con.sql(f"""
        WITH classified AS (
            SELECT ticker, {candidate} AS candidate, {main} AS main,
                {reference} AS reference
            FROM windows WHERE {_predicate(start, stop)}
        ), by_ticker AS (
            SELECT ticker, count(*) AS n,
                count(*) FILTER(WHERE candidate = 0) AS low_n,
                count(*) FILTER(WHERE candidate = 1) AS medium_n,
                count(*) FILTER(WHERE candidate = 2) AS high_n,
                count(*) FILTER(WHERE candidate != main) AS changed_main,
                count(*) FILTER(WHERE candidate != reference) AS changed_reference
            FROM classified GROUP BY ticker
        )
        SELECT count(*) AS tickers, sum(n) AS windows,
            avg(100.0 * low_n / n) AS low_pct,
            avg(100.0 * medium_n / n) AS medium_pct,
            avg(100.0 * high_n / n) AS high_pct,
            100.0 * sum(changed_main) / sum(n) AS changed_main_pct,
            avg(100.0 * changed_main / n) AS changed_main_equal_pct,
            100.0 * sum(changed_reference) / sum(n) AS changed_q2023_pct
        FROM by_ticker
    """).df().iloc[0].to_dict()


def review_boundaries(con, run_dir, main_bounds, calibration_start="2023-01-01",
                      calibration_stop="2024-01-01", early_start="2020-01-01",
                      early_stop="2023-01-01"):
    """Читает готовые окна; не регистрирует states и не перезаписывает основные границы."""
    if not early_start < early_stop <= calibration_start < calibration_stop:
        raise ValueError("Периоды должны идти последовательно и не пересекаться")
    _state(main_bounds)
    q2023 = _weighted_quantiles(con, calibration_start, calibration_stop)
    qearly = _weighted_quantiles(con, early_start, early_stop)

    def row(label, period, bounds, start, stop):
        metrics = _measure(con, start, stop, bounds, main_bounds, q2023)
        return {
            "Вариант": label, "Период калибровки": period,
            "Нижняя граница, %": 100 * bounds[0], "Верхняя граница, %": 100 * bounds[1],
            "Низкая, %": metrics["low_pct"], "Средняя, %": metrics["medium_pct"],
            "Высокая, %": metrics["high_pct"], "Акций": int(metrics["tickers"]),
            "Окон": int(metrics["windows"]),
            "Смена отн. основных, % окон": metrics["changed_main_pct"],
            "Смена отн. основных, среднее по акциям, %": metrics["changed_main_equal_pct"],
            "Смена отн. квантилей 2023, % окон": metrics["changed_q2023_pct"],
        }

    calibration = pd.DataFrame([
        row("Основные округлённые границы", "2023", main_bounds, calibration_start, calibration_stop),
        row("Общие квантили 33/67", "2023", q2023, calibration_start, calibration_stop),
    ]).drop(columns=["Смена отн. основных, % окон", "Смена отн. основных, среднее по акциям, %",
                     "Смена отн. квантилей 2023, % окон"])
    early = pd.DataFrame([
        row("Основные округлённые границы", "2023", main_bounds, early_start, early_stop),
        row("Общие квантили 33/67", "2023", q2023, early_start, early_stop),
        row("Общие квантили 33/67", "2020–2022", qearly, early_start, early_stop),
    ])
    with redirect_stdout(StringIO()):
        folder = Path(run_dir) / "boundary_check"
        st.save_table(calibration, folder, "calibration_2023_comparison")
        st.save_table(early, folder, "early_boundary_sensitivity")
    return calibration, early


def show_tables(calibration, early):
    from IPython.display import display
    for title, table in [("Доли состояний на периоде настройки 2023 года", calibration),
                         ("Чувствительность состояний 2020–2022 годов", early)]:
        print(title)
        formats = {column: "{:.3f}" for column in table if "%" in column}
        display(table.style.format(formats, na_rep="—"))
