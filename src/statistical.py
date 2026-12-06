"""Состояния, небольшие сводки и оформление расчётного анализа."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_data import literal, timed, write_json

TREND_LABELS = {"up": "Восходящий", "down": "Нисходящий", "flat": "Нет выраженного тренда"}
VOL_LABELS = {"low": "Низкая", "medium": "Средняя", "high": "Высокая"}
TREND_COLORS = {"up": "#8B5CF6", "down": "#2563EB", "flat": "#7DD3FC"}
VOL_COLORS = {"low": "#7DD3FC", "medium": "#2563EB", "high": "#8B5CF6"}
TREND_THRESHOLD = 0.3
VOLATILITY_LOW = 0.003
VOLATILITY_HIGH = 0.007


def setup_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "figure.dpi": 110,
                         "savefig.facecolor": "white", "axes.titlelocation": "left"})


def register_states(con, lower=None, upper=None, trend_threshold=TREND_THRESHOLD):
    trend_threshold = float(trend_threshold)
    if not np.isfinite(trend_threshold) or not 0 < trend_threshold <= 1:
        raise ValueError("Граница направленности должна лежать в (0, 1].")
    if (lower is None) != (upper is None):
        raise ValueError("Нужно задать обе границы волатильности или оставить обе None.")
    if lower is None:
        vol_case = "NULL::VARCHAR"
    else:
        lower, upper = float(lower), float(upper)
        if not np.isfinite([lower, upper]).all() or not 0 < lower < upper:
            raise ValueError("Ожидаются конечные границы 0 < нижняя < верхняя, в долях.")
        vol_case = (f"CASE WHEN NOT eligible THEN NULL WHEN volatility < {lower!r} THEN 'low' "
                    f"WHEN volatility < {upper!r} THEN 'medium' ELSE 'high' END")
    con.sql(f"""
        SELECT w.*, s.sector, s.security_name,
            CASE WHEN NOT eligible THEN NULL WHEN direction >= {trend_threshold!r} THEN 'up'
                 WHEN direction <= {-trend_threshold!r} THEN 'down' ELSE 'flat' END AS trend_state,
            {vol_case} AS vol_state
        FROM windows w LEFT JOIN sectors s USING (ticker)
    """).create_view("states", replace=True)


def availability(con):
    return con.sql("""
        SELECT ticker, min(window_end) AS first_observed, max(window_end) AS last_observed,
            count(*) AS observed_endpoints, count(*) FILTER (WHERE eligible) AS valid_windows,
            100.0 * count(*) FILTER (WHERE eligible) / count(*) AS coverage_pct,
            count(*) FILTER (WHERE quality_reason = 'insufficient_history') AS warmup,
            count(*) FILTER (WHERE quality_reason = 'gap_in_window') AS gaps,
            count(*) FILTER (WHERE quality_reason = 'invalid_price') AS invalid_prices
        FROM windows GROUP BY ticker ORDER BY ticker
    """).df()


def calibration(con, start, stop, bin_width=0.00025):
    predicate = f"eligible AND window_end >= TIMESTAMP {literal(start)} AND window_end < TIMESTAMP {literal(stop)}"
    frame = con.sql(f"""
        SELECT ticker, count(*) AS n_windows, min(volatility) AS minimum,
            quantile_cont(volatility, 0.10) AS q10,
            quantile_cont(volatility, 0.25) AS q25,
            quantile_cont(volatility, 0.50) AS median,
            quantile_cont(volatility, 0.75) AS q75,
            quantile_cont(volatility, 0.90) AS q90, max(volatility) AS maximum
        FROM windows WHERE {predicate} GROUP BY ticker ORDER BY ticker
    """).df()
    if frame.empty:
        raise ValueError("На периоде настройки нет пригодных окон. Измените период после проверки охвата.")
    # Шаг 0,00025 в долях соответствует 0,025 процентного пункта.
    # Полный диапазон до максимума сохраняем, в том числе редкий правый хвост.
    if bin_width <= 0:
        raise ValueError("Ширина интервала должна быть положительной.")
    n_bins = int(np.floor(frame.maximum.max() / bin_width)) + 2
    histogram = con.sql(f"""
        WITH counts AS (
            SELECT ticker, CAST(floor(volatility / {float(bin_width)}) AS BIGINT) AS bin,
                count(*) AS n FROM windows WHERE {predicate} GROUP BY ticker, bin
        ), totals AS (SELECT ticker, sum(n) AS total FROM counts GROUP BY ticker)
        SELECT b.bin, b.bin * {float(bin_width)} AS left_edge,
            (b.bin + 1) * {float(bin_width)} AS right_edge,
            avg(coalesce(c.n, 0) * 1.0 / t.total) AS fraction
        FROM totals t CROSS JOIN range({n_bins}) b(bin)
        LEFT JOIN counts c ON c.ticker=t.ticker AND c.bin=b.bin
        GROUP BY b.bin ORDER BY b.bin
    """).df()
    return frame, histogram


def shares(con, kind, period="week"):
    if kind not in {"trend", "vol"} or period not in {"week", "quarter"}:
        raise ValueError("Неизвестный тип сводки.")
    if kind == "vol":
        require_volatility(con)
    states = TREND_LABELS if kind == "trend" else VOL_LABELS
    field = kind + "_state"
    parts = [f"100.0 * count(*) FILTER (WHERE {field} = {literal(state)}) / "
             f"nullif(count({field}), 0) AS {state}" for state in states]
    return con.sql(f"""
        SELECT ticker, sector, CAST(date_trunc('{period}', window_end) AS DATE) AS period,
            min(window_end) AS first_observed, max(window_end) AS last_observed,
            count(*) AS observed_endpoints, count({field}) AS n_windows,
            100.0 * count({field}) / count(*) AS coverage_pct, {', '.join(parts)}
        FROM states GROUP BY ticker, sector, period ORDER BY period, ticker
    """).df()


def sector_shares(frame, kind):
    columns = list(TREND_LABELS if kind == "trend" else VOL_LABELS)
    good = frame.loc[frame.n_windows.gt(0)].copy()
    if good.empty:
        return pd.DataFrame(columns=["period", "sector", "n_tickers", "n_windows", *columns])
    return good.groupby(["period", "sector"], as_index=False).agg(
        **{c: (c, "mean") for c in columns}, n_tickers=("ticker", "nunique"),
        n_windows=("n_windows", "sum"), mean_coverage_pct=("coverage_pct", "mean"))


def quarter_shares(frame, kind):
    columns = list(TREND_LABELS if kind == "trend" else VOL_LABELS)
    good = frame.loc[frame.n_windows.gt(0)]
    return good.groupby("period", as_index=False).agg(
        **{c: (c, "mean") for c in columns}, n_tickers=("ticker", "nunique"),
        n_windows=("n_windows", "sum"), first_observed=("first_observed", "min"),
        last_observed=("last_observed", "max"))


def correlation(con, kind, weekly):
    if kind == "trend":
        frame = sector_shares(weekly, "trend")
        frame["value"] = frame["up"] - frame["down"]
    elif kind == "vol":
        frame = con.sql("""
            WITH per_ticker AS (
                SELECT ticker, sector, CAST(date_trunc('week', window_end) AS DATE) AS period,
                       median(volatility) AS value
                FROM states WHERE eligible GROUP BY ticker, sector, period
            ) SELECT period, sector, avg(value) AS value, count(*) AS n_tickers
              FROM per_ticker GROUP BY period, sector ORDER BY period, sector
        """).df()
    else:
        raise ValueError(kind)
    pivot = frame.pivot(index="period", columns="sector", values="value")
    corr = pivot.corr(min_periods=3)
    mask = pivot.notna().astype("int64")
    pairs = mask.T.dot(mask)
    return frame, corr, pairs


def joint_tables(con):
    require_volatility(con)
    # Нулевые сочетания добавляем только для акций с совместными оценками.
    con.execute("""CREATE OR REPLACE TEMP VIEW joint_grid AS
        WITH base AS (
            SELECT ticker, CAST(date_trunc('quarter', window_end) AS DATE) AS period,
                   trend_state, vol_state FROM states
            WHERE trend_state IS NOT NULL AND vol_state IS NOT NULL
        ), counts AS (
            SELECT ticker, period, trend_state, vol_state, count(*) AS n
            FROM base GROUP BY ALL
        ), totals AS (SELECT ticker, period, count(*) AS n_total FROM base GROUP BY ALL)
        SELECT t.ticker, t.period, a.trend_state, b.vol_state, coalesce(c.n, 0) AS n, t.n_total
        FROM totals t CROSS JOIN (VALUES ('up'), ('down'), ('flat')) a(trend_state)
        CROSS JOIN (VALUES ('low'), ('medium'), ('high')) b(vol_state)
        LEFT JOIN counts c USING (ticker, period, trend_state, vol_state)
    """)
    overall = con.sql("""
        WITH by_ticker AS (
            SELECT ticker, trend_state, vol_state, 100.0 * sum(n) / sum(n_total) AS pct
            FROM joint_grid GROUP BY ticker, trend_state, vol_state
        ) SELECT trend_state, vol_state, avg(pct) AS pct, count(*) AS n_tickers
          FROM by_ticker GROUP BY trend_state, vol_state
    """).df()
    conditional = con.sql("""
        WITH denominators AS (
            SELECT ticker, period, trend_state, sum(n) AS denominator
            FROM joint_grid GROUP BY ticker, period, trend_state
        ), by_ticker AS (
            SELECT g.*, d.denominator, 100.0 * n / denominator AS pct
            FROM joint_grid g JOIN denominators d USING (ticker, period, trend_state)
            WHERE denominator > 0
        ) SELECT period, trend_state, vol_state, avg(pct) AS pct,
                 count(*) AS n_tickers, sum(n) AS n_windows
          FROM by_ticker GROUP BY period, trend_state, vol_state
          ORDER BY period, trend_state, vol_state
    """).df()
    return overall, conditional


def example(con, ticker, start, stop):
    if pd.Timestamp(stop) - pd.Timestamp(start) > pd.Timedelta(days=14):
        raise ValueError("Для подробного графика выберите не более 14 дней.")
    result = con.sql(f"""SELECT window_end, pr_close, eligible, quality_reason,
        direction, volatility, trend_state, vol_state FROM states
        WHERE ticker={literal(ticker)} AND window_end >= TIMESTAMP {literal(start)}
          AND window_end < TIMESTAMP {literal(stop)} ORDER BY window_end""").df()
    if result.empty:
        raise ValueError("В выбранном примере нет наблюдений; измените акцию или даты.")
    return result


def peak_examples(frame, n=3):
    """Иллюстрации: наибольшее значение за день, затем до n разных дней."""
    good = frame.loc[frame.volatility.notna()].copy()
    good["date"] = pd.to_datetime(good.window_end).dt.date
    return good.sort_values(["volatility", "window_end"], ascending=[False, True]).drop_duplicates("date").head(n)


def save_table(frame, run_dir, name, index=False):
    folder = Path(run_dir) / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    with timed("Сохранение сводки", run_dir, table=name):
        frame.to_parquet(folder / f"{name}.parquet", index=index)
        frame.to_csv(folder / f"{name}.csv", index=index, encoding="utf-8")
    return frame


def save_figure(fig, run_dir, name):
    folder = Path(run_dir) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    with timed("Сохранение рисунка", run_dir, figure=name):
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(folder / f"{name}.svg", bbox_inches="tight")


def plot_example(frame, ticker, kind, lower=None, upper=None, trend_threshold=TREND_THRESHOLD):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    data = frame.set_index("window_end")
    # Только визуальная сетка: отсутствие наблюдений остаётся NaN, цены не заполняются.
    data = data.reindex(pd.date_range(data.index.min(), data.index.max(), freq="5min"))
    axes[0].plot(data.index, data.pr_close, color="#475569", linewidth=1)
    axes[0].set_ylabel("Цена закрытия, руб.")
    field = "direction" if kind == "trend" else "volatility"
    scale = 1 if kind == "trend" else 100
    axes[1].plot(data.index, data[field] * scale, color="#A78BFA", linewidth=.8)
    labels = TREND_LABELS if kind == "trend" else VOL_LABELS
    colors = TREND_COLORS if kind == "trend" else VOL_COLORS
    for key, label in labels.items():
        mask = data[kind + "_state"].eq(key)
        axes[1].scatter(data.index[mask], data.loc[mask, field] * scale, s=9, color=colors[key], label=label)
    levels = [-trend_threshold, trend_threshold] if kind == "trend" else [lower * 100, upper * 100]
    for level in levels:
        axes[1].axhline(level, color="#64748B", linestyle="--", linewidth=.8)
    if kind == "trend":
        axes[1].set_ylim(-1.08, 1.08)
    else:
        peaks = peak_examples(frame)
        axes[1].scatter(peaks.window_end, peaks.volatility * 100, facecolors="none", edgecolors="#312E81", s=70)
    axes[1].set_ylabel("Направленность" if kind == "trend" else "Волатильность за 2 часа, %")
    axes[1].set_xlabel("Дата и время исходных отметок; точка — окончание окна")
    axes[1].legend(ncol=3, fontsize=8)
    fig.suptitle(f"{ticker}: {'направленность' if kind == 'trend' else 'волатильность'} | "
                 f"{frame.window_end.min():%d.%m.%Y}–{frame.window_end.max():%d.%m.%Y}")
    return fig


def plot_shares(frame, kind, title, label_column="period", horizontal=True):
    import matplotlib.pyplot as plt
    labels = TREND_LABELS if kind == "trend" else VOL_LABELS
    colors = TREND_COLORS if kind == "trend" else VOL_COLORS
    if frame.empty:
        raise ValueError("Для выбранного графика нет сводных данных.")
    frame = frame.copy()
    text = frame[label_column].astype(str).tolist()
    size = max(4, len(frame) * .24 + 1.5) if horizontal else 5
    fig, ax = plt.subplots(figsize=(12, size), layout="constrained")
    offset = np.zeros(len(frame))
    positions = np.arange(len(frame))
    for key, label in labels.items():
        values = frame[key].to_numpy(dtype=float)
        if horizontal:
            ax.barh(positions, values, left=offset, color=colors[key], label=label)
        else:
            ax.bar(positions, values, bottom=offset, color=colors[key], label=label)
        offset = offset + values
    if horizontal:
        ax.set(yticks=positions, yticklabels=text, xlim=(0, 100), xlabel="Доля полученных оценок, %")
        ax.invert_yaxis()
    else:
        ax.set(xticks=positions, xticklabels=text, ylim=(0, 100), ylabel="Средняя доля оценок, %")
        ax.tick_params(axis="x", rotation=60)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.15), ncol=3, fontsize=8)
    return fig


def plot_weekly_lines(frame, kind, title):
    """Три доли во времени; пропущенные недели не соединяются линией."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    labels = TREND_LABELS if kind == "trend" else VOL_LABELS
    colors = TREND_COLORS if kind == "trend" else VOL_COLORS
    if frame.empty:
        raise ValueError("Для выбранного периода нет недельных оценок.")
    data = frame.copy()
    data["period"] = pd.to_datetime(data["period"])
    if data.period.duplicated().any():
        raise ValueError("Для линии требуется одна строка на неделю: выберите одну акцию.")
    data = data.set_index("period").sort_index()
    weeks = pd.date_range(data.index.min(), data.index.max(), freq="W-MON")
    data = data.reindex(weeks)
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    for (key, label), marker in zip(labels.items(), ["^", "v", "o"]):
        ax.plot(data.index, data[key], color=colors[key], marker=marker,
                linewidth=2, markersize=5, label=label)
    ax.set(ylim=(0, 100), ylabel="Доля полученных оценок, %", xlabel="Начало недели", title=title)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=max(1, len(weeks)//10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    ax.tick_params(axis="x", rotation=40)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.17), ncol=3, frameon=False, fontsize=9)
    return fig


def plot_ticker_dots(frame, kind, title):
    """Три цветные точки на акцию, общая процентная шкала."""
    import matplotlib.pyplot as plt
    labels = TREND_LABELS if kind == "trend" else VOL_LABELS
    colors = TREND_COLORS if kind == "trend" else VOL_COLORS
    if frame.empty:
        raise ValueError("Для выбранной недели нет оценок по акциям.")
    if frame.ticker.duplicated().any():
        raise ValueError("Для точечного сравнения требуется одна строка на акцию.")
    data = frame.sort_values("ticker").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, max(5, len(data)*.27+1.5)), layout="constrained")
    positions = np.arange(len(data))
    for ((key, label), offset, marker) in zip(labels.items(), [-.18, 0, .18], ["^", "v", "o"]):
        ax.scatter(data[key], positions+offset, color=colors[key], marker=marker,
                   s=35, label=label, zorder=3)
    ax.set(yticks=positions, yticklabels=data.ticker, xlim=(0, 100),
           xlabel="Доля полученных оценок, %", title=title)
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=.15)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.08), ncol=3, frameon=False, fontsize=9)
    return fig


def plot_correlation(corr, pairs, title):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("purple_blue", ["#6D28D9", "#F8FAFC", "#0284C7"])
    cmap.set_bad("#E2E8F0")
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    im = ax.imshow(corr.to_numpy(float), vmin=-1, vmax=1, cmap=cmap)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=55, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            ax.text(j, i, "—" if pd.isna(value) else f"{value:.2f}", ha="center", va="center",
                    color="white" if pd.notna(value) and abs(value) > .65 else "#0F172A", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=.7, label="Корреляция Пирсона недельных рядов")
    ax.set_title(title + "\nОбщие доступные недели; число недель — в отдельной таблице")
    return fig


def plot_calibration(histogram, low=0.003, high=0.007):
    """Основная область и полный хвост одной гистограммы с общими границами."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter
    from matplotlib.patches import Patch
    data = histogram.copy()
    if {"left_edge", "right_edge"}.issubset(data.columns):
        left = data.left_edge.to_numpy(dtype=float) * 100
        right = data.right_edge.to_numpy(dtype=float) * 100
    else:
        # Старые сохранённые сводки отображаем с их настоящим крупным шагом.
        left = np.expm1(data.bin.to_numpy(dtype=float) * .1)
        right = np.expm1((data.bin.to_numpy(dtype=float) + 1) * .1)
    low_pct, high_pct = low * 100, high * 100
    colors = np.where(left >= high_pct - 1e-10, VOL_COLORS["high"],
                      np.where(left >= low_pct - 1e-10, VOL_COLORS["medium"], VOL_COLORS["low"]))
    occupied = data.fraction.to_numpy(dtype=float) > 0
    full_max = max(1.5, float(right[occupied].max())) if occupied.any() else 1.5
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, limit, title in zip(axes, [1.5, full_max],
                               ["Основная область: 0–1,5%", "Полный диапазон и правый хвост"]):
        ax.bar(left, data.fraction.to_numpy(dtype=float) * 100,
               width=right-left, align="edge", color=colors, edgecolor="white", linewidth=.25)
        ax.axvline(low_pct, color=VOL_COLORS["low"], linestyle="--", linewidth=1.5)
        ax.axvline(high_pct, color=VOL_COLORS["high"], linestyle="--", linewidth=1.5)
        ax.set(xlim=(0, limit), ylim=(0, None), title=title,
               xlabel="Волатильность за 2 часа, %", ylabel="Средняя доля окон акции в интервале, %")
        ax.grid(axis="y", alpha=.2)
    axes[0].xaxis.set_major_locator(FixedLocator([0, .3, .7, 1, 1.5]))
    # На полном диапазоне расширяем область небольших значений; доли не меняются.
    axes[1].set_xscale("function", functions=(np.log1p, np.expm1))
    ticks = np.array([0, .3, .7, 1, 2, 5, 10, 20, 50, 100])
    axes[1].xaxis.set_major_locator(FixedLocator(ticks[ticks <= full_max]))
    axes[1].set_xlabel("Волатильность за 2 часа, % (нелинейная ось)")
    for ax in axes:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    handles = [Patch(facecolor=VOL_COLORS[k], label=label) for k, label in
               [("low", "Низкая: менее 0,3%"), ("medium", "Средняя: 0,3–0,7%"), ("high", "Высокая: от 0,7%")]]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Распределение волатильности за период настройки: одинаковый вес акций")
    return fig


def require_volatility(con):
    if con.sql("SELECT 1 FROM states WHERE vol_state IS NOT NULL LIMIT 1").fetchone() is None:
        raise ValueError("Нет классифицированных окон волатильности. Сначала выполните ячейку границ и состояний.")


def share_notes(frame, kind):
    """Короткое описание фактических диапазонов, без выдуманных численных выводов."""
    labels = TREND_LABELS if kind == "trend" else VOL_LABELS
    if frame.empty:
        return "**Результат.** Для выбранного периода нет доступной сводки."
    available = frame.loc[frame.n_windows.gt(0)] if "n_windows" in frame else frame
    if available.empty:
        return "**Результат.** Пригодные оценки отсутствуют."
    text = "; ".join(f"{label.lower()} — {available[key].min():.1f}–{available[key].max():.1f}%"
                     for key, label in labels.items())
    return (f"**Результат.** Диапазоны долей в показанных строках: {text}. "
            "Доли описывают двухчасовые оценки, а не независимые эпизоды. "
            "Неполное покрытие и число участвующих акций учитываем по таблице.")


def correlation_notes(corr, pairs):
    values = [(corr.index[i], corr.columns[j], float(corr.iloc[i, j]), int(pairs.iloc[i, j]))
              for i in range(len(corr)) for j in range(i+1, len(corr)) if pd.notna(corr.iloc[i, j])]
    if not values:
        return "**Результат.** Недостаточно непостоянных совместных недельных рядов для корреляции."
    low, high = min(values, key=lambda x: x[2]), max(values, key=lambda x: x[2])
    return (f"**Результат.** Наибольший коэффициент: «{high[0]}» и «{high[1]}» — {high[2]:.2f} "
            f"({high[3]} общих недель); наименьший: «{low[0]}» и «{low[1]}» — {low[2]:.2f} "
            f"({low[3]} недель). Сравниваются недельные показатели, а не цены. "
            "Корреляция не доказывает причинность; меняющийся состав и отрасли с одной акцией ограничивают вывод.")


def volatility_example_notes(frame):
    valid = frame.loc[frame.volatility.notna()]
    if valid.empty:
        return "**Результат.** В выбранном примере нет пригодных двухчасовых оценок."
    top = valid.loc[valid.volatility.idxmax()]
    return (f"**Результат.** На выбранном участке волатильность составляет "
            f"{valid.volatility.min()*100:.3f}–{valid.volatility.max()*100:.3f}%. "
            f"Максимальная оценка относится к окну, заканчивающемуся {top.window_end:%d.%m.%Y %H:%M}. "
            "Это величина колебаний, не итоговое изменение цены. Отмеченные пики — иллюстрации; "
            "их причины по этому графику установить нельзя.")


def joint_notes(overall):
    if overall.empty:
        return "**Результат.** Совместные пригодные оценки отсутствуют."
    row = overall.loc[overall.pct.idxmax()]
    return (f"**Результат.** Наиболее распространённое сочетание — "
            f"«{TREND_LABELS[row.trend_state]} / {VOL_LABELS[row.vol_state]}»: {row.pct:.1f}%. "
            "Это средняя доля сочетания при одинаковом весе акций; сумма девяти клеток — 100%. "
            "Распространённость сочетания не доказывает причинную связь.")


def plot_joint(overall):
    import matplotlib.pyplot as plt
    matrix = overall.pivot(index="trend_state", columns="vol_state", values="pct").reindex(
        index=list(TREND_LABELS), columns=list(VOL_LABELS))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    image = ax.imshow(matrix, cmap="BuPu", vmin=0)
    ax.set_xticks(range(3), VOL_LABELS.values())
    ax.set_yticks(range(3), TREND_LABELS.values())
    ax.set(xlabel="Уровень волатильности", ylabel="Состояние тренда",
           title="Сочетания за весь период: сумма девяти долей — 100%")
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            value = matrix.iloc[i, j]
            ax.text(j, i, "—" if pd.isna(value) else f"{value:.1f}%", ha="center", va="center",
                    color="white" if pd.notna(value) and value > matrix.max().max() * .6 else "#0F172A")
    fig.colorbar(image, ax=ax, label="Средняя доля сочетания, %")
    return fig


def plot_joint_quarters(conditional):
    import matplotlib.pyplot as plt
    quarters = sorted(conditional.period.unique())
    if not quarters:
        raise ValueError("Нет совместных оценок.")
    fig, ax = plt.subplots(figsize=(max(12, len(quarters) * .6), 6), layout="constrained")
    for j, trend in enumerate(TREND_LABELS):
        selected = conditional.loc[conditional.trend_state.eq(trend)]
        pivot = selected.pivot(index="period", columns="vol_state", values="pct").reindex(
            index=quarters, columns=list(VOL_LABELS))
        offset = np.zeros(len(quarters))
        x = np.arange(len(quarters)) + (j - 1) * .25
        for vol in VOL_LABELS:
            values = pivot[vol].to_numpy(float)
            ax.bar(x, values, bottom=offset, width=.23, color=VOL_COLORS[vol],
                   label=VOL_LABELS[vol] if j == 0 else None)
            offset += values
    ax.set_xticks(range(len(quarters)), [str(pd.Period(q, freq="Q")) for q in quarters], rotation=60)
    ax.set(ylim=(0, 100), ylabel="Доля внутри состояния тренда, %",
           title="Слева направо в квартале: восходящий / нисходящий / нет тренда")
    ax.legend(ncol=3, title="Волатильность", loc="upper center",
              bbox_to_anchor=(.5, 1.19), frameon=False)
    return fig


def export_states(con, run_dir, lower, upper, calibration_start, calibration_stop,
                  trend_threshold=TREND_THRESHOLD):
    register_states(con, lower, upper, trend_threshold=trend_threshold)
    folder = Path(run_dir) / "states"
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    months = con.sql("SELECT DISTINCT date_trunc('month', window_end)::DATE FROM states ORDER BY 1").fetchall()
    for (month,) in months:
        target = folder / f"states_{month:%Y-%m}.parquet"
        temporary = target.with_suffix(".tmp.parquet")
        with timed("Сохранение состояний", run_dir, partition=str(month)):
            con.execute(f"COPY (SELECT * FROM states WHERE date_trunc('month', window_end)::DATE = "
                        f"DATE {literal(month)}) TO {literal(temporary.as_posix())} "
                        "(FORMAT PARQUET, COMPRESSION ZSTD)")
            temporary.replace(target)
        files.append(target.relative_to(Path(run_dir)).as_posix())
    windows_meta = json.loads((Path(run_dir) / "windows_meta.json").read_text(encoding="utf-8"))
    write_json(Path(run_dir) / "states_meta.json", dict(
        schema_version=1, files=files, window_config=windows_meta["config"],
        key=["ticker", "window_end"], trend_threshold=float(trend_threshold), volatility_lower=float(lower),
        volatility_upper=float(upper), volatility_units="fraction, not annualized",
        volatility_boundaries="low: V<lower; medium: lower<=V<upper; high: V>=upper",
        calibration_start=calibration_start, calibration_stop_exclusive=calibration_stop,
        before_calibration_stop="retrospective descriptive labels, not out-of-sample",
        classification_date="2026-09-18", historical_classification=False,
        sector_stability_assumption=True, source_windows="windows_meta.json",
        trend_labels=TREND_LABELS, volatility_labels=VOL_LABELS))


def plot_quarter_lines(frame, kind, title):
    """Три доли по кварталам; отсутствующие кварталы остаются разрывами."""
    import matplotlib.pyplot as plt
    labels = TREND_LABELS if kind == "trend" else VOL_LABELS
    colors = TREND_COLORS if kind == "trend" else VOL_COLORS
    if frame.empty:
        raise ValueError("Для выбранного периода нет квартальных оценок.")
    data = frame.copy()
    data["quarter"] = pd.to_datetime(data["period"]).dt.to_period("Q")
    if data.quarter.duplicated().any():
        raise ValueError("Для графика требуется одна строка на квартал.")
    data = data.set_index("quarter").sort_index()
    quarters = pd.period_range(data.index.min(), data.index.max(), freq="Q")
    data = data.reindex(quarters)
    positions = np.arange(len(quarters))
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    for (key, label), marker in zip(labels.items(), ["^", "v", "o"]):
        ax.plot(positions, data[key], color=colors[key], marker=marker,
                linewidth=2, markersize=5, label=label)
    ax.set(xticks=positions, xticklabels=quarters.astype(str), ylim=(0, 100),
           xlabel="Квартал", ylabel="Средняя доля оценок, %", title=title)
    ax.tick_params(axis="x", rotation=60)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.17), ncol=3,
              frameon=False, fontsize=9)
    return fig


def _plot_period_heatmap(frame, kind, title, frequency):
    """Доли состояний по периодам: общая шкала и подписи процентов."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    labels = TREND_LABELS if kind == "trend" else VOL_LABELS
    if frame.empty:
        raise ValueError("Для выбранного периода нет оценок.")
    data = frame.copy()
    data["period"] = pd.to_datetime(data["period"])
    if data.period.duplicated().any():
        raise ValueError("Требуется одна строка на период: выберите одну акцию или отрасль.")
    data = data.set_index("period").sort_index()
    periods = pd.date_range(data.index.min(), data.index.max(), freq=frequency)
    values = data.reindex(periods)[list(labels)].to_numpy(dtype=float).T
    cmap = LinearSegmentedColormap.from_list("weekly_shares", ["#F0F9FF", "#7DD3FC", "#2563EB", "#8B5CF6"])
    cmap.set_bad("#E5E7EB")
    fig, ax = plt.subplots(figsize=(max(10, min(16, len(periods) * .65)), 3.8), layout="constrained")
    im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            text = "—" if not np.isfinite(value) else f"{value:.1f}".replace(".", ",")
            ax.text(col, row, text, ha="center", va="center", fontsize=8 if len(periods) > 20 else 9,
                    color="white" if np.isfinite(value) and value >= 50 else "#172554")
    period_labels = periods.to_period("Q").astype(str) if frequency == "QS" else periods.strftime("%d.%m.%Y")
    ax.set(xticks=np.arange(len(periods)), xticklabels=period_labels,
           yticks=np.arange(len(labels)), yticklabels=list(labels.values()),
           xlabel="Квартал" if frequency == "QS" else "Начало недели", title=title)
    ax.tick_params(axis="x", rotation=45)
    ax.set_xticks(np.arange(-.5, len(periods), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(im, ax=ax, label="Доля полученных оценок, %", shrink=.85)
    return fig


def plot_weekly_heatmap(frame, kind, title):
    """Недельные доли: состояния по строкам, недели по столбцам."""
    return _plot_period_heatmap(frame, kind, title, "W-MON")


def plot_quarter_heatmap(frame, kind, title):
    """Квартальные доли: состояния по строкам, кварталы по столбцам."""
    return _plot_period_heatmap(frame, kind, title, "QS")


def plot_joint_high_quarters(frame):
    """Доля высокой волатильности отдельно внутри каждого состояния тренда."""
    high = frame.loc[frame.vol_state.eq("high")]
    values = high.pivot(index="period", columns="trend_state", values="pct")
    values = values.reindex(columns=list(TREND_LABELS)).reset_index()
    fig = plot_quarter_heatmap(values, "trend", "Высокая волатильность внутри состояний тренда по кварталам")
    fig.axes[1].set_ylabel("Доля высокой волатильности внутри состояния тренда, %")
    return fig
