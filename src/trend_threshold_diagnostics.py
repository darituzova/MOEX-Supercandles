"""Локальная чувствительность порога по уже сохранённым окнам, без пересчёта цен."""
import pandas as pd

from analysis_data import literal, timed


def review_thresholds(con, start="2023-01-01", stop="2024-01-01", run_dir=None):
    """Вызывается пользователем в ноутбуке после open_windows; метки не изменяет."""
    if pd.Timestamp(start) >= pd.Timestamp(stop):
        raise ValueError("Некорректный период настройки.")
    query = f"""
        WITH selected AS (
            SELECT ticker, direction FROM windows WHERE eligible
            AND window_end >= TIMESTAMP {literal(start)} AND window_end < TIMESTAMP {literal(stop)}
        ), per_ticker AS (
            SELECT ticker, threshold, count(*) AS n_windows,
                100.0 * count(*) FILTER (WHERE direction >= threshold) / count(*) AS up_pct,
                100.0 * count(*) FILTER (WHERE direction <= -threshold) / count(*) AS down_pct,
                100.0 * count(*) FILTER (WHERE abs(direction) < threshold) / count(*) AS no_trend_pct
            FROM selected CROSS JOIN (VALUES (0.2), (0.25), (0.3), (0.4), (0.5)) t(threshold)
            GROUP BY ticker, threshold
        ) SELECT threshold, count(*) AS n_tickers, sum(n_windows) AS n_windows,
            avg(up_pct) AS up_pct, avg(down_pct) AS down_pct, avg(no_trend_pct) AS no_trend_pct,
            min(up_pct + down_pct) AS min_ticker_trend_pct,
            max(up_pct + down_pct) AS max_ticker_trend_pct
          FROM per_ticker GROUP BY threshold ORDER BY threshold
    """
    if run_dir is None:
        result = con.sql(query).df()
    else:
        with timed("Чувствительность границы направленности на настройке", run_dir):
            result = con.sql(query).df()
    if result.empty:
        raise ValueError("На периоде настройки нет пригодных окон.")
    return result.rename(columns={"threshold": "Порог", "n_tickers": "Акций", "n_windows": "Окон",
        "up_pct": "Восходящий, %", "down_pct": "Нисходящий, %", "no_trend_pct": "Нет выраженного, %",
        "min_ticker_trend_pct": "Минимальная доля трендов у акции, %",
        "max_ticker_trend_pct": "Максимальная доля трендов у акции, %"})
