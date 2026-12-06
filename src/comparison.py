"""Согласованность сохранённых состояний: общий набор окон, равный вес акций."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import heapq
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from analysis_data import literal, write_json

COLORS = {"trend": "#8B5CF6", "vol": "#38BDF8"}
TASKS = {"trend": "Тренды", "vol": "Волатильность"}
STATES = {"trend": {"up", "down", "flat"}, "vol": {"low", "medium", "high"}}
NAMES = {"ticker": "Акция", "sector": "Отрасль", "n_windows": "Сопоставимых окон",
         "task": "Задача", "calculated": "Расчётное состояние", "ml": "ML-состояние", "n": "Окон",
         "first": "Первая оценка", "last": "Последняя оценка",
         "observed": "Наблюдаемых моментов", "common_pct": "Сопоставимых, %",
         "n_tickers": "Акций", "n_kappa": "Акций с обеими каппами",
         "trend_agreement": "Совпадение: тренды, %", "vol_agreement": "Совпадение: волатильность, %",
         "trend_kappa": "Каппа: тренды", "vol_kappa": "Каппа: волатильность",
         "trend_kappa_reason": "Причина NULL каппы: тренды",
         "vol_kappa_reason": "Причина NULL каппы: волатильность",
         "agreement_difference": "Разность совпадений, п.п.", "kappa_difference": "Разность капп",
         "calculated_trend": "Доступен расчётный тренд", "ml_trend": "Доступен ML-тренд",
         "calculated_vol": "Доступна расчётная волатильность", "ml_vol": "Доступна ML-волатильность",
         "sector_note": "Ограничение отрасли"}


@contextmanager
def measure(run_dir, stage, **details):
    """Измеряем завершённую операцию; регистрация ленивого запроса выделяется отдельно."""
    begin = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        elapsed = perf_counter() - started
        folder = Path(run_dir)
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(stage=stage, seconds=elapsed, status=status, scope="execution",
                   started_at=begin, recorded_at=datetime.now(timezone.utc).isoformat(), **details)
        with (folder / "timings.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Нет сохранённого результата: {path}. Завершите соответствующий ноутбук.")
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _paths(items, folder):
    paths = [Path(item) if Path(item).is_absolute() else Path(folder) / item for item in items]
    _require(bool(paths), f"Пустой список файлов в {folder}.")
    _require(len({str(p.resolve()) for p in paths}) == len(paths), "В манифесте повторяются файлы.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Файл из манифеста не найден: {path}")
    return [str(p.resolve()) for p in paths]


def read_inputs(statistical_dir, ml_dir, start, stop):
    """Проверяем происхождение результатов, не загружая модели и исходные признаки."""
    statistical_dir, ml_dir = Path(statistical_dir), Path(ml_dir)
    windows = _json(statistical_dir / "windows_meta.json")
    states = _json(statistical_dir / "states_meta.json")
    result = _json(ml_dir / "ml_results_meta.json")
    setup = _json(ml_dir / "ml_config.json")
    selected = _json(ml_dir / "selected_models.json")
    config = windows["config"]
    _require(config == states["window_config"] == result["window_config"] == setup["window_config"],
             "Различаются параметры сохранённых окон первого и второго ноутбуков.")
    _require((config["minutes"], config["step_minutes"]) == (120, 5), "Нужны окно 120 минут и шаг 5 минут.")
    _require(config["start"] <= start < stop <= config["stop"], "Период сравнения вне сохранённой истории.")
    _require(result["test_period"] == {"start": start, "stop_exclusive": stop},
             "Период сравнения должен совпадать с итоговым проверочным периодом второго ноутбука.")
    _require(setup["statistical_states"] == states,
             "Расчётные состояния изменены после подготовки ML. Нельзя смешивать версии запусков.")
    _require(result["selected_models"] == selected, "Итог ML и выбранные модели относятся к разным версиям.")
    _require(result.get("base_ready_for_comparison") is True, "У основных ML-моделей не установлены состояния.")
    _require(result.get("interpretation_period") == "training only", "Названия ML-групп должны быть заданы на обучении.")
    _require(states.get("classification_date") == "2026-09-18", "Неожиданная дата отраслевого среза.")
    _require(states["calibration_stop_exclusive"] <= start, "Настройка границ пересекается с проверочным периодом.")
    for key in ["trend_labels", "volatility_labels"]:
        kind = "trend" if key == "trend_labels" else "vol"
        _require(set(states[key]) == STATES[kind], f"Неожиданные названия расчётных состояний: {kind}.")
    sources = {"calculated": _paths(states["files"], statistical_dir)}
    manifests = {}
    for kind in TASKS:
        m = _json(ml_dir / f"predictions_base_{kind}.json")
        manifests[kind] = m
        _require(result["base_predictions"][kind] == m, f"Итог ML и манифест {kind} различаются.")
        _require(m["task"] == kind and m["variant"] == "base", "Для гипотез нужны только основные ценовые модели.")
        _require(m["start"] == start and m["stop_exclusive"] == stop, f"Не совпадает проверочный период {kind}.")
        _require(m["config"]["validation_stop"] == start and m["config"]["test_stop"] == stop,
                 "Проверочный период не согласован с конфигурацией ML.")
        _require(m["key"] == states["key"] == result["key"] == ["ticker", "window_end"], "Различаются ключи окон.")
        _require(m["semantic_ok"] and set(m["mapping"].values()) == STATES[kind]
                 and len(m["mapping"]) == 3, f"Смысл трёх групп {kind} не подтверждён.")
        _require(m["mapping"] == selected[kind]["mapping"]
                 and m["prediction_signature"] == selected[kind]["signature"],
                 f"Оценки {kind} не соответствуют выбранной модели.")
        _require(selected[kind]["interpretation_period"] == "training only", "Интерпретация задана не на обучении.")
        sources[kind] = _paths(m["files"], ml_dir)
    return dict(start=start, stop=stop, window_config=config, sources=sources,
                states=states, ml=result, manifests=manifests, windows=windows)


def input_overview(inputs):
    s = inputs["states"]
    return pd.DataFrame([{
        "Период": f"{inputs['start']} — {inputs['stop']} (правая граница не включена)",
        "Окно, мин": 120, "Шаг, мин": 5, "Граница D": s["trend_threshold"],
        "Границы V, %": f"{100*s['volatility_lower']:g}; {100*s['volatility_upper']:g}",
        "ML": "Основные ценовые модели", "Интерпретация ML": "По обучающим данным"}])


def _validate_month(con, table, kind):
    row = con.sql(f"""SELECT count(*)-count(DISTINCT(ticker,window_end)),
        count(*) FILTER(WHERE ticker IS NULL OR window_end IS NULL),
        count(*) FILTER(WHERE eligible IS NULL OR (eligible AND
            (window_start IS NULL OR window_end-window_start != INTERVAL '120 minutes'
             OR CAST(window_start AS DATE) != CAST(window_end AS DATE))))
        FROM {table}""").fetchone()
    _require(not any(row), f"Дубликаты, пустые ключи или несовместимые окна в {table}: {row}.")
    columns = ["trend_state", "vol_state"] if kind == "calculated" else ["ml_state"]
    for column in columns:
        task = "trend" if column == "trend_state" else "vol" if column == "vol_state" else kind
        allowed = ",".join(literal(s) for s in sorted(STATES[task]))
        bad = con.sql(f"SELECT count(*) FROM {table} WHERE {column} IS NOT NULL "
                      f"AND ({column} NOT IN ({allowed}) OR NOT eligible)").fetchone()[0]
        _require(bad == 0, f"Недопустимое состояние или оценка непригодного окна: {table}.{column}.")


def compare_saved(con, inputs, sectors_file, run_dir):
    """Читаем узкие результаты по месяцам; в pandas попадают только счётчики."""
    run_dir = Path(run_dir)
    with measure(run_dir, "Регистрация результатов", scope_detail="lazy_query_setup"):
        for kind, files in inputs["sources"].items():
            con.read_parquet(files, hive_partitioning=False).create_view(f"cmp_source_{kind}", replace=True)
    with measure(run_dir, "Чтение справочника"):
        sectors = con.read_parquet(str(sectors_file)).project("ticker, sector").df()
    _require(not sectors.empty and not sectors.ticker.duplicated().any()
             and not sectors[["ticker", "sector"]].isna().any().any(), "Некорректный отраслевой справочник.")
    con.register("cmp_sector_reference", sectors)
    coverage, counts = [], []
    start, stop = pd.Timestamp(inputs["start"]), pd.Timestamp(inputs["stop"])
    months = pd.date_range(start.to_period("M").start_time, stop, freq="MS", inclusive="left")
    common = """c_eligible AND t_eligible AND v_eligible AND calculated_trend IS NOT NULL
        AND calculated_vol IS NOT NULL AND ml_trend IS NOT NULL AND ml_vol IS NOT NULL"""
    for month in months:
        lo, hi = max(month, start), min(month + pd.offsets.MonthBegin(1), stop)
        predicate = f"window_end >= TIMESTAMP {literal(lo)} AND window_end < TIMESTAMP {literal(hi)}"
        with measure(run_dir, "Чтение узких результатов", month=str(month.date())):
            for kind in ["calculated", "trend", "vol"]:
                columns = "eligible, trend_state, vol_state, sector AS saved_sector" if kind == "calculated" else "feature_eligible AS eligible, ml_state"
                con.execute(f"CREATE OR REPLACE TEMP TABLE cmp_{kind} AS SELECT ticker, window_start, "
                            f"window_end, {columns} FROM cmp_source_{kind} WHERE {predicate}")
        with measure(run_dir, "Проверка ключей и состояний", month=str(month.date())):
            for kind in ["calculated", "trend", "vol"]:
                _validate_month(con, f"cmp_{kind}", kind)
            sector_changes = con.sql("""SELECT count(*) FROM cmp_calculated c
                LEFT JOIN cmp_sector_reference s USING(ticker)
                WHERE c.saved_sector IS DISTINCT FROM s.sector OR s.ticker IS NULL""").fetchone()[0]
            _require(sector_changes == 0, "Отрасли сохранённых состояний не совпадают с текущим справочником.")
        with measure(run_dir, "Соединение оценок", month=str(month.date())):
            con.execute("""CREATE OR REPLACE TEMP TABLE cmp_joined AS
                SELECT ticker, window_end, c.window_start AS c_start, t.window_start AS t_start,
                    v.window_start AS v_start, c.eligible AS c_eligible, t.eligible AS t_eligible,
                    v.eligible AS v_eligible, c.trend_state AS calculated_trend,
                    c.vol_state AS calculated_vol, t.ml_state AS ml_trend, v.ml_state AS ml_vol
                FROM cmp_calculated c FULL OUTER JOIN cmp_trend t USING(ticker,window_end)
                FULL OUTER JOIN cmp_vol v USING(ticker,window_end)""")
        with measure(run_dir, "Расчёт счётчиков согласованности", month=str(month.date())):
            mismatch = con.sql("""SELECT count(*) FROM cmp_joined WHERE
                (c_start IS NOT NULL AND t_start IS NOT NULL AND c_start != t_start) OR
                (c_start IS NOT NULL AND v_start IS NOT NULL AND c_start != v_start) OR
                (t_start IS NOT NULL AND v_start IS NOT NULL AND t_start != v_start)""").fetchone()[0]
            _require(mismatch == 0, "Начала окон различаются при одинаковом ключе окончания.")
            # Все четыре оценки сравниваются на одном пересечении пригодных окон.
            con.execute(f"CREATE OR REPLACE TEMP TABLE cmp_common AS SELECT * FROM cmp_joined "
                        f"WHERE {common} AND c_start >= TIMESTAMP {literal(start)}")
            cov = con.sql(f"""SELECT ticker,count(*) AS observed,
                count(*) FILTER(WHERE calculated_trend IS NOT NULL AND c_eligible) AS calculated_trend,
                count(*) FILTER(WHERE calculated_vol IS NOT NULL AND c_eligible) AS calculated_vol,
                count(*) FILTER(WHERE ml_trend IS NOT NULL AND t_eligible) AS ml_trend,
                count(*) FILTER(WHERE ml_vol IS NOT NULL AND v_eligible) AS ml_vol,
                count(*) FILTER(WHERE {common} AND c_start >= TIMESTAMP {literal(start)}) AS n_windows,
                min(window_end) FILTER(WHERE {common} AND c_start >= TIMESTAMP {literal(start)}) AS first,
                max(window_end) FILTER(WHERE {common} AND c_start >= TIMESTAMP {literal(start)}) AS last
                FROM cmp_joined GROUP BY ticker""").df()
            coverage.append(cov)
            for kind in TASKS:
                counts.append(con.sql(f"""SELECT ticker,{literal(kind)} AS task,
                    calculated_{kind} AS calculated,ml_{kind} AS ml,count(*) AS n
                    FROM cmp_common GROUP BY ticker,calculated,ml""").df())
    with measure(run_dir, "Расчёт итоговых показателей"):
        cov = pd.concat(coverage, ignore_index=True)
        sums = ["observed", "calculated_trend", "ml_trend", "calculated_vol", "ml_vol", "n_windows"]
        cov = cov.groupby("ticker", as_index=False).agg(**{c: (c, "sum") for c in sums},
                                                       first=("first", "min"), last=("last", "max"))
        _require(not cov.empty, "В выбранном периоде нет наблюдений.")
        cov["common_pct"] = 100 * cov.n_windows / cov.observed
        count = pd.concat(counts, ignore_index=True)
        count = count.groupby(["ticker", "task", "calculated", "ml"], as_index=False).n.sum()
        metrics = ticker_metrics(count)
        _require(set(cov.ticker) <= set(sectors.ticker), "В отраслевом справочнике отсутствуют акции из результатов.")
        cov = sectors.merge(cov, on="ticker", how="left", validate="one_to_one")
        cov[sums] = cov[sums].fillna(0).astype("int64")
        metrics = metrics.merge(cov[["ticker", "sector", "first", "last"]], on="ticker", validate="one_to_one")
    source_files = [{"path": name, "bytes": Path(name).stat().st_size,
                     "mtime_ns": Path(name).stat().st_mtime_ns}
                    for files in inputs["sources"].values() for name in files]
    metadata = dict(start=inputs["start"], stop_exclusive=inputs["stop"],
                    first_common=str(metrics["first"].min()), last_common=str(metrics["last"].max()),
                    common_observed=int(cov.n_windows.sum()), tickers=int(len(metrics)),
                    missing_tickers=cov.loc[cov.n_windows.eq(0), "ticker"].tolist(),
                    classification_date="2026-09-18", historical_classification=False,
                    window_minutes=120, step_minutes=5, common_four_states=True,
                    equal_ticker_weight=True, kappa="unweighted Cohen", ml_mapping="unchanged from training",
                    source_files=source_files, window_config=inputs["window_config"],
                    calculated_definition=inputs["states"],
                    selected_models=inputs["ml"]["selected_models"])
    with measure(run_dir, "Сохранение сравнения"):
        save_table(count, run_dir, "state_pair_counts")
        save_table(cov, run_dir, "availability_full")
        save_table(metrics, run_dir, "agreement_by_ticker_full")
        write_json(run_dir / "comparison_meta.json", metadata)
    return cov, metrics, metadata


def agreement_metrics(counts):
    """Каппа вычисляется из малой таблицы сопряжённости, без разворачивания окон."""
    total = int(counts.n.sum())
    if not total:
        return dict(n_windows=0, agreement=np.nan, kappa=np.nan, reason="Нет совместных окон")
    match = int(counts.loc[counts.calculated.eq(counts.ml), "n"].sum())
    a = counts.groupby("calculated").n.sum().to_dict()
    b = counts.groupby("ml").n.sum().to_dict()
    expected = sum(int(a.get(s, 0)) * int(b.get(s, 0)) for s in set(a) | set(b))
    denominator = total * total - expected
    kappa = (match * total - expected) / denominator if denominator else np.nan
    return dict(n_windows=total, agreement=100 * match / total, kappa=kappa,
                reason="Оба подхода всегда выбирают одно и то же единственное состояние" if not denominator else "")


def ticker_metrics(counts):
    _require(not counts.empty, "Нет окон со всеми четырьмя оценками. Проверьте доступность результатов.")
    rows = []
    for ticker, data in counts.groupby("ticker", sort=True):
        row = {"ticker": ticker}
        for kind in TASKS:
            value = agreement_metrics(data.loc[data.task.eq(kind)])
            if "n_windows" in row:
                _require(row["n_windows"] == value["n_windows"], "Для задач использованы разные окна.")
            row["n_windows"] = value["n_windows"]
            row[f"{kind}_agreement"] = value["agreement"]
            row[f"{kind}_kappa"] = value["kappa"]
            row[f"{kind}_kappa_reason"] = value["reason"]
        row["agreement_difference"] = row["trend_agreement"] - row["vol_agreement"]
        row["kappa_difference"] = row["trend_kappa"] - row["vol_kappa"]
        rows.append(row)
    return pd.DataFrame(rows)


def overview(metrics):
    paired = metrics.trend_kappa.notna() & metrics.vol_kappa.notna()
    rows = []
    for kind in TASKS:
        rows.append({"Задача": TASKS[kind], "Акций в сравнении": len(metrics),
                     "Средняя доля совпадений, %": metrics[f"{kind}_agreement"].mean(),
                     "Средняя каппа Коэна": metrics.loc[paired, f"{kind}_kappa"].mean(),
                     "Акций для расчёта средней каппы": int(paired.sum())})
    return pd.DataFrame(rows)


def sector_metrics(metrics):
    rows = []
    for sector, data in metrics.groupby("sector", sort=True):
        paired = data.trend_kappa.notna() & data.vol_kappa.notna()
        row = dict(sector=sector, n_tickers=len(data), n_windows=int(data.n_windows.sum()),
                   n_kappa=int(paired.sum()), first=data["first"].min(), last=data["last"].max(),
                   sector_note="Одна акция; обобщение ограничено" if len(data) == 1 else "")
        for kind in TASKS:
            row[f"{kind}_agreement"] = data[f"{kind}_agreement"].mean()
            row[f"{kind}_kappa"] = data.loc[paired, f"{kind}_kappa"].mean()
        row["agreement_difference"] = row["trend_agreement"] - row["vol_agreement"]
        row["kappa_difference"] = row["trend_kappa"] - row["vol_kappa"]
        rows.append(row)
    return pd.DataFrame(rows)


def sector_ranges(sectors):
    rows = []
    for kind in TASKS:
        for field, label in [("agreement", "Совпадение, %"), ("kappa", "Каппа")]:
            values = sectors[f"{kind}_{field}"].dropna()
            if values.empty:
                rows.append({"Задача": TASKS[kind], "Показатель": label, "Отраслей": 0,
                             "Минимум": np.nan, "Максимум": np.nan, "Размах": np.nan})
            else:
                rows.append({"Задача": TASKS[kind], "Показатель": label, "Отраслей": len(values),
                             "Минимум": values.min(), "Максимум": values.max(),
                             "Размах": values.max() - values.min()})
    return pd.DataFrame(rows)


def display_table(frame, kind):
    columns = {
        "availability": ["ticker", "first", "last", "n_windows", "common_pct"],
        "ticker": ["ticker", "n_windows", "trend_agreement", "vol_agreement", "trend_kappa", "vol_kappa",
                   "agreement_difference", "kappa_difference"],
        "sector": ["sector", "n_tickers", "trend_agreement", "vol_agreement", "trend_kappa", "vol_kappa",
                   "agreement_difference", "kappa_difference"],
    }[kind]
    return frame[columns].rename(columns=NAMES)


def kappa_missing(metrics):
    rows = []
    for kind in TASKS:
        for r in metrics.loc[metrics[f"{kind}_kappa"].isna()].itertuples():
            rows.append({"Акция": r.ticker, "Задача": TASKS[kind], "Каппа": np.nan,
                         "Причина": getattr(r, f"{kind}_kappa_reason")})
    return pd.DataFrame(rows, columns=["Акция", "Задача", "Каппа", "Причина"])


def save_table(frame, run_dir, name):
    folder = Path(run_dir) / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / f"{name}.parquet", index=False)
    frame.rename(columns=NAMES).to_csv(folder / f"{name}.csv", index=False,
                                       encoding="utf-8-sig", na_rep="NULL")


def save_figure(fig, run_dir, name):
    folder = Path(run_dir) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    with measure(run_dir, "Сохранение рисунка", figure=name):
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(folder / f"{name}.svg", bbox_inches="tight", facecolor="white")


def _period_caption(meta):
    return (f"Период: {meta['start']} — {meta['stop_exclusive']} (правая граница не включена). "
            "Двухчасовые окна, шаг 5 минут.")


def plot_tickers(metrics, meta):
    import matplotlib.pyplot as plt
    data = metrics.sort_values(["agreement_difference", "ticker"], ascending=[False, True])
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(10, max(5, .27 * len(data) + 1.6)), layout="constrained")
    ax.hlines(y, data.trend_agreement, data.vol_agreement, color="#CBD5E1", linewidth=1)
    for kind in TASKS:
        ax.scatter(data[f"{kind}_agreement"], y, color=COLORS[kind], s=30, label=TASKS[kind], zorder=3)
    ax.set(yticks=y, yticklabels=data.ticker, xlim=(0, 100), xlabel="Совпадение состояний, %",
           title=f"Гипотеза 1: согласованность по акциям (n = {len(data)})")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.6 / fig.get_figheight()), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.supxlabel(_period_caption(meta), fontsize=9)
    return fig


def plot_tickers_two_panels(metrics, meta):
    import matplotlib.pyplot as plt
    data = metrics.sort_values(["agreement_difference", "ticker"], ascending=[False, True])
    _require(not data.empty, "Нет акций для построения графика.")
    middle = (len(data) + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, .27 * middle + 1.8)),
                             sharex=True, layout="constrained")
    for panel, (ax, part) in enumerate(zip(axes, [data.iloc[:middle], data.iloc[middle:]])):
        if part.empty:
            ax.set_axis_off()
            continue
        y = np.arange(len(part))
        ax.hlines(y, part.trend_agreement, part.vol_agreement, color="#CBD5E1", linewidth=1)
        for kind in TASKS:
            ax.scatter(part[f"{kind}_agreement"], y, color=COLORS[kind], s=30,
                       label=TASKS[kind], zorder=3)
        first = panel * middle + 1
        ax.set(yticks=y, yticklabels=part.ticker, xlim=(0, 100),
               ylim=(middle - .4, -.6), xlabel="Совпадение состояний, %",
               title=f"Акции {first}–{first + len(part) - 1}")
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"Гипотеза 1: согласованность по акциям (n = {len(data)})\n"
                 + _period_caption(meta), fontsize=10)
    return fig


def plot_tickers_wide(metrics, meta):
    import matplotlib.pyplot as plt
    data = metrics.sort_values(["agreement_difference", "ticker"], ascending=[False, True])
    _require(not data.empty, "Нет акций для построения графика.")
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(16, 5.4), layout="constrained")
    ax.vlines(x, data.trend_agreement, data.vol_agreement, color="#CBD5E1", linewidth=1)
    for kind in TASKS:
        ax.scatter(x, data[f"{kind}_agreement"], color=COLORS[kind], s=30,
                   label=TASKS[kind], zorder=3)
    ax.set(xticks=x, xticklabels=data.ticker, ylim=(0, 100),
           ylabel="Совпадение состояний, %", xlabel="Акции")
    ax.tick_params(axis="x", rotation=90, labelsize=9)
    ax.grid(axis="x", visible=False)
    ax.margins(x=.015)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"Гипотеза 1: согласованность по акциям (n = {len(data)})\n"
                 + _period_caption(meta), fontsize=10)
    return fig


def plot_sectors(sectors, meta):
    import matplotlib.pyplot as plt
    data = sectors.sort_values("sector")
    y = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(14, max(4.2, .5 * len(data) + 1.5)),
                             sharey=True, sharex=True, layout="constrained")
    labels = [f"{r.sector} (n = {r.n_tickers}{'; одна акция' if r.n_tickers == 1 else ''})"
              for r in data.itertuples()]
    for kind, ax in zip(TASKS, axes):
        values = data[f"{kind}_agreement"]
        ax.barh(y, values, height=.55, color=COLORS[kind])
        for pos, value in zip(y, values):
            ax.text(value - 1 if value > 92 else value + .8, pos, f"{value:.1f}%", va="center",
                    ha="right" if value > 92 else "left", fontsize=9)
        ax.set(yticks=y, yticklabels=labels, xlim=(0, 100), ylim=(len(data) - .5, -.5),
               xlabel="Среднее совпадение состояний, %", title=TASKS[kind])
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Гипотеза 2: согласованность по отраслям\n" + _period_caption(meta), fontsize=10)
    return fig


def research_summary(metrics, sectors):
    paired = metrics.trend_kappa.notna() & metrics.vol_kappa.notna()
    da = metrics.agreement_difference.mean()
    dk = metrics.loc[paired, "kappa_difference"].mean()
    sector_d = [sectors[f"{k}_agreement"].max() - sectors[f"{k}_agreement"].min() for k in TASKS]
    return pd.DataFrame([
        {"Гипотеза": "1. Совпадение выше для трендов",
         "Основные результаты": f"Разность средних совпадений: {da:.2f} п.п.; разность средних капп: "
             + (f"{dk:.3f}" if pd.notna(dk) else "NULL") + f" (парных акций: {int(paired.sum())})",
         "Вывод": "Содержательный вывод после анализа результатов",
         "Ограничения": "Нет эталона; окна перекрываются; граница практической существенности не задана"},
        {"Гипотеза": "2. Согласованность различается между отраслями",
         "Основные результаты": f"Размах отраслевых совпадений: тренды {sector_d[0]:.2f} п.п.; "
                                f"волатильность {sector_d[1]:.2f} п.п.",
         "Вывод": "Содержательный вывод после анализа результатов",
         "Ограничения": "Неравный состав отраслей; покрытие; фиксированный срез 18.09.2026; критерий различий не задан"}])


def timing_summary(statistical_dir, ml_dir, run_dir, session_started_at):
    """Объединяем интервалы внутри этапа, не складывая вложенные замеры."""
    groups = ["Чтение и подготовка аналитических данных", "Формирование окон и признаков",
              "Расчётные методы", "Обучение кластеризации", "Применение", "Сравнение и сохранение"]
    exact = {
        "Регистрация источников и проверка справочника": 0,
        "Окна: чтение, расчёт и запись": 1, "Чтение цен, лаги и запись признаков": 1,
        "Активность, временные соединения и запись": 1,
        "Дневной контекст и новостные агрегаты": 1,
        "Чтение ограниченных обучающей и настроечной выборок": 0,
        "Окончательный отбор обучения": 0, "Отбор увеличенной обучающей выборки": 0,
        "Преобразование ограниченных матриц": 1,
        "Пробное обучение": 3, "Обучение модели": 3, "Повтор обучения для устойчивости групп": 3,
        "Применение на обучении и настройке": 4, "Чтение, применение и запись состояний ML": 4,
        "Чтение узких результатов": 0, "Чтение справочника": 0,
        "Проверка ключей и состояний": 5, "Соединение оценок": 5,
        "Расчёт счётчиков согласованности": 5, "Расчёт итоговых показателей": 5,
        "Отраслевое усреднение": 5, "Построение графика гипотезы 1": 5,
        "Построение графика гипотезы 2": 5,
        "Сохранение сравнения": 5, "Сохранение итоговых таблиц": 5, "Сохранение рисунка": 5,
        "Сохранение сводки": 5, "Запись сводки ML": 5, "Сохранение состояний": 5,
    }
    rows = []
    for name, folder in [("Расчётный", statistical_dir), ("ML", ml_dir), ("Сравнение", run_dir)]:
        path = Path(folder) / "timings.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []
        selected = []
        for row in records:
            if row.get("status") != "ok" or row.get("scope") == "query_setup":
                continue
            end = pd.Timestamp(row["recorded_at"])
            if name == "Сравнение" and end < pd.Timestamp(session_started_at):
                continue
            stage = row["stage"]
            if stage in exact:
                group = exact[stage]
            elif name == "Расчётный" and any(s in stage for s in ["доли", "Корреляция", "Распределение", "Сочетания", "Высокая волатильность внутри"]):
                group = 2
            elif stage.startswith("Запись расширенных") or stage.startswith("Запись признаков"):
                group = 1
            else:
                continue
            begin = pd.Timestamp(row["started_at"]) if row.get("started_at") else end - pd.Timedelta(seconds=row["seconds"])
            selected.append((group, begin, end))
        # Для всех этапов используем непересекающиеся сегменты временной шкалы.
        totals = {i: 0. for i in range(len(groups))}
        events = {}
        for i, (group, begin, end) in enumerate(selected):
            events.setdefault(begin, []).append((True, i))
            events.setdefault(end, []).append((False, i))
        active, heap, previous = set(), [], None
        for moment in sorted(events):
            while heap and heap[0][2] not in active:
                heapq.heappop(heap)
            if previous is not None and heap:
                totals[heap[0][1]] += (moment - previous).total_seconds()
            for adding, i in events[moment]:
                group, begin, end = selected[i]
                if adding:
                    active.add(i)
                    heapq.heappush(heap, ((end - begin).value, group, i))
                else:
                    active.discard(i)
            previous = moment
        for i, stage in enumerate(groups):
            present = [r for r in selected if r[0] == i]
            rows.append({"Источник": name, "Этап": stage,
                         "Секунд": totals[i] if present else np.nan,
                         "Замеров": len(present),
                         "Охват": "Текущий запуск" if name == "Сравнение" else "Накопленная история запусков"})
    return pd.DataFrame(rows)
