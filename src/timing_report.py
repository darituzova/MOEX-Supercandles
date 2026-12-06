"""Чтение сохранённых замеров. Рыночные таблицы и notebook outputs не используются."""
from pathlib import Path
import json
import math
import re

import pandas as pd
import matplotlib.pyplot as plt

SOURCES = {
    "Расчётный": "results/statistical/statistical_v1/timings.jsonl",
    "ML": "results/ml/ml_v1/timings.jsonl",
    "Сравнение": "results/comparison/timings.jsonl",
}
MARKERS = {
    "Расчётный": "Регистрация источников и проверка справочника",
    "ML": "Связь с результатами первого ноутбука",
    "Сравнение": "Регистрация результатов",
}
COMPACT_FRAGMENTS = {"Расчётный": 25, "ML": 14, "Сравнение": 11}


def load_compact_inputs(root):
    """Служебная настройка и чтение согласованных измерений для компактного отчёта."""
    pd.options.display.float_format = "{:,.2f}".format
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
    logs, _ = load_journals(root)
    selected, selection = choose_fragments(logs, fragment_catalog(logs), COMPACT_FRAGMENTS)
    return logs, selected, selection


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Некорректная строка {number} в {path}") from error
    return records


def load_journals(root):
    frames, inventory = [], []
    for source, relative in SOURCES.items():
        path = Path(root) / relative
        records = read_jsonl(path)
        inventory.append({"Источник": source, "Файл": relative,
                          "Записей": len(records), "Доступен": path.is_file()})
        fragment = 0
        for number, record in enumerate(records, 1):
            if record["stage"] == MARKERS[source]:
                fragment += 1
            seconds = float(record["seconds"])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"Некорректное время: {relative}, строка {number}")
            end = pd.to_datetime(record["recorded_at"], utc=True)
            start = (pd.to_datetime(record["started_at"], utc=True)
                     if record.get("started_at") else end - pd.Timedelta(seconds=seconds))
            frames.append({**record, "source": source, "line": number,
                           "fragment": fragment, "begin": start, "end": end})
    columns = ["source", "stage", "seconds", "status", "scope", "scope_detail",
               "partition", "month", "model", "table", "figure", "kind", "algorithm",
               "begin", "end", "fragment", "line"]
    return pd.DataFrame(frames).reindex(columns=columns), pd.DataFrame(inventory)


def fragment_catalog(logs):
    rows = []
    for (source, fragment), part in logs.groupby(["source", "fragment"], sort=False):
        ok = part[part.status.eq("ok")]
        base = ok[ok.stage.eq("Чтение, применение и запись состояний ML")]
        rows.append({"Источник": source, "Фрагмент": fragment,
                     "Начало UTC": part.begin.min(), "Конец UTC": part.end.max(),
                     "Записей": len(part), "Ошибок": int(part.status.ne("ok").sum()),
                     "Этапов": part.stage.nunique(),
                     "Месяцев записи состояний": ok.loc[ok.stage.eq("Сохранение состояний"), "partition"].nunique(),
                     "Базовых ML-моделей": base.loc[base.model.isin(["base/trend", "base/vol"]), "model"].nunique(),
                     "Месяцев JOIN": ok.loc[ok.stage.eq("Соединение оценок"), "month"].nunique()})
    return pd.DataFrame(rows)


def choose_fragments(logs, catalog, requested):
    """Предлагаем фрагменты с фактическими операциями, не объявляя их полным прогоном."""
    parts, choices = [], []
    for source in SOURCES:
        candidates = catalog[catalog["Источник"].eq(source)] if not catalog.empty else catalog
        if candidates.empty:
            choices.append({"Источник": source, "Фрагмент": None, "Основание": "Журнал отсутствует или пуст"})
            continue
        number = requested.get(source)
        reason = "Задан явно"
        if number is None:
            criterion = {"Расчётный": "Месяцев записи состояний", "ML": "Базовых ML-моделей", "Сравнение": "Месяцев JOIN"}[source]
            eligible = candidates[candidates[criterion].ge(2 if source == "ML" else 1)]
            number = int((eligible if not eligible.empty else candidates).iloc[-1]["Фрагмент"])
            reason = "Последний фрагмент с нужными операциями; полнота требует проверки"
        part = logs[logs.source.eq(source) & logs.fragment.eq(number)].copy()
        if part.empty:
            raise ValueError(f"Нет фрагмента {number}: {source}")
        parts.append(part)
        choices.append({"Источник": source, "Фрагмент": number, "Основание": reason,
                        "Начало UTC": part.begin.min(), "Конец UTC": part.end.max()})
    selected = pd.concat(parts, ignore_index=True) if parts else logs.iloc[:0].copy()
    return selected, pd.DataFrame(choices)


def execution_rows(frame):
    return frame[frame.status.eq("ok") & ~frame.scope.isin(["setup", "query_setup"])
                 & ~frame.scope_detail.eq("lazy_query_setup")].copy()


def repetition_report(selected):
    keys = ["source", "stage", "partition", "month", "model", "table", "figure", "kind", "algorithm"]
    counts = execution_rows(selected).groupby(keys, dropna=False, sort=False).size().rename("Записей").reset_index()
    return counts[counts["Записей"].gt(1)].rename(columns={"source": "Источник", "stage": "Операция"})


def interval_seconds(frame):
    """Длина объединения интервалов: вложенный замер не прибавляется повторно."""
    if frame.empty:
        return float("nan")
    intervals = sorted(zip(frame.begin, frame.end))
    start, end = intervals[0]
    total = 0.
    for left, right in intervals[1:]:
        if left <= end:
            end = max(end, right)
        else:
            total += (end - start).total_seconds()
            start, end = left, right
    return total + (end - start).total_seconds()


def operation_table(selected):
    rows = []
    for (source, stage), part in execution_rows(selected).groupby(["source", "stage"], sort=False):
        rows.append({"Источник": source, "Операция": stage, "Секунд": interval_seconds(part),
                     "Записей": len(part), "Месяцев/разделов": part.partition.combine_first(part.month).nunique(),
                     "Модели": ", ".join(sorted(part.model.dropna().unique()))})
    return pd.DataFrame(rows, columns=["Источник", "Операция", "Секунд", "Записей", "Месяцев/разделов", "Модели"])


def download_log_example(path, ticker="AFKS", dataset="tradestats", limit=3):
    """Показываем реальные строки примера без временных меток запуска."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 6 and parts[1:4] == ["DONE", ticker, dataset]:
            rows.append(" | ".join(parts[1:]))
            if len(rows) == limit:
                break
    return "\n".join(rows)


def download_report(path, used):
    """Учитываем только DONE с положительным числом строк, включая догрузки."""
    columns = ["Набор", "Акций", "Операций DONE", "Повторных DONE", "Секунд", "Часов", "Последние DONE, с", "Используется"]
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame(columns=columns), pd.DataFrame(), pd.DataFrame()
    rows, events = [], []
    pattern = re.compile(r"^(.*?)\s*\|\s*DONE\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(\d+) строк\s*\|\s*([\d.,]+) сек")
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        match = pattern.search(line)
        if match:
            stamp, ticker, dataset, count, seconds = match.groups()
            rows.append({"timestamp": stamp.strip(), "ticker": ticker, "dataset": dataset,
                         "rows": int(count), "seconds": float(seconds.replace(",", ".")), "line": number})
        if "| СТАРТ |" in line or "| ФИНИШ |" in line:
            events.append({"Событие": line.strip()})
    if not rows:
        raise ValueError("Лог есть, но записи DONE ожидаемого формата не найдены")
    details = pd.DataFrame(rows)
    details = details[details["rows"].gt(0)].copy()
    details["latest_for_pair"] = ~details.duplicated(["ticker", "dataset"], keep="last")
    table = details.groupby("dataset", sort=False).agg(**{
        "Акций": ("ticker", "nunique"), "Операций DONE": ("ticker", "size"),
        "Секунд": ("seconds", "sum")}).reset_index(names="Набор")
    table["Повторных DONE"] = table["Операций DONE"] - table["Акций"]
    latest = details[details.latest_for_pair].groupby("dataset").seconds.sum()
    table["Последние DONE, с"] = table["Набор"].map(latest)
    table["Часов"] = table["Секунд"] / 3600
    table["Используется"] = table["Набор"].isin(used)
    return table[columns], details, pd.DataFrame(events)


def preparation_report(root):
    rows = []
    for name in ["tradestats", "orderstats", "exchange_rates", "key_rate", "rvi_daily", "moex_sectors", "financial_news"]:
        path = Path(root) / "data_clean/meta" / f"{name}_meta.json"
        meta = read_json(path)
        storage = meta.get("storage", {})
        seconds = storage.get("write_seconds")
        measured = seconds is not None
        if measured and (not math.isfinite(float(seconds)) or float(seconds) < 0):
            raise ValueError(f"Некорректное время в {path}")
        rows.append({"Источник": name, "Секунд": float(seconds) if measured else float("nan"),
                     "Строк": meta.get("rows"), "Акций": meta.get("tickers"),
                     "Дата подготовки": meta.get("prepared_at"),
                     "Состав замера": storage.get("timing_scope", "COPY: чтение, отложенные преобразования и запись" if measured and name in ["tradestats", "orderstats"] else "Не установлен"),
                     "Статус": "Сохранённый замер" if measured else "Нет отдельного замера в проверенном поле метаданных",
                     "Файл": str(path.relative_to(root))})
    return pd.DataFrame(rows)


def application_report(root, selected):
    """Детализация внутри выбранных внешних интервалов применения, без второго суммирования."""
    outer = execution_rows(selected)
    outer = outer[outer.source.eq("ML") & outer.stage.eq("Чтение, применение и запись состояний ML")]
    rows = []
    for record in read_jsonl(Path(root) / "results/ml/ml_v1/application_timings.jsonl"):
        if not record.get("recorded_at"):
            continue
        end = pd.to_datetime(record["recorded_at"], utc=True)
        month, model = str(record.get("month")), record.get("model")
        match = outer[outer.model.eq(model) & outer.partition.astype(str).str.startswith(month)]
        if not ((match.begin <= end) & (match.end >= end)).any():
            continue
        for key, label in [("query_setup_seconds", "Задание запроса"), ("read_seconds", "Чтение и выполнение запроса"),
                           ("transform_seconds", "Преобразование признаков"), ("predict_seconds", "Прогноз"), ("write_seconds", "Запись")]:
            if key in record:
                value = float(record[key])
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Некорректное время в application_timings.jsonl")
                rows.append({"Модель": model, "Месяц": month, "Операция": label, "Секунд": value})
    detail = pd.DataFrame(rows, columns=["Модель", "Месяц", "Операция", "Секунд"])
    if detail.empty:
        return detail, detail.copy()
    summary = detail.groupby(["Модель", "Операция"], sort=False).agg(**{
        "Секунд": ("Секунд", "sum"), "Месяцев": ("Месяц", "nunique"), "Записей": ("Месяц", "size")}).reset_index()
    return summary, detail


def context_report(root):
    """Параметры для проверки сопоставимости; список файлов не открывается."""
    rows = []
    for relative in ["results/statistical/statistical_v1/windows_meta.json",
                     "results/ml/ml_v1/predictions_base_trend.json",
                     "results/ml/ml_v1/predictions_base_vol.json",
                     "results/comparison/comparison_meta.json"]:
        meta = read_json(Path(root) / relative)
        config = meta.get("config", {})
        rows.append({"Файл": relative, "Начало": meta.get("start", config.get("start")),
                     "Конец, исключая": meta.get("stop_exclusive", config.get("stop")),
                     "Файлов результата": len(meta["files"]) if isinstance(meta.get("files"), list) else None,
                     "Обучающих окон": meta.get("training_rows"),
                     "Признаков": len(meta["features"]) if isinstance(meta.get("features"), list) else None,
                     "Алгоритм": meta.get("algorithm"), "Метаданные доступны": bool(meta)})
    return pd.DataFrame(rows)


def plot_preparation(table):
    data = table.dropna(subset=["Секунд"]).sort_values("Секунд")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    if not data.empty:
        colors = data["Источник"].map({"tradestats": "#8B5CF6", "orderstats": "#2563EB"}).fillna("#7DD3FC")
        bars = ax.barh(data["Источник"], data["Секунд"], color=colors)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_xlim(0, data["Секунд"].max() * 1.25 if data["Секунд"].max() else 1)
    else:
        ax.text(.5, .5, "Нет сохранённых замеров подготовки", ha="center", transform=ax.transAxes)
    ax.set(title="Подготовка: доступные сохранённые интервалы", xlabel="Секунды")
    fig.tight_layout()
    return fig


def plot_methods(operations):
    # Панели имеют собственные шкалы: это структура затрат, а не рейтинг скорости.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, source, color in zip(axes, SOURCES, ["#347b98", "#c67c43", "#6b8e63"]):
        data = operations[operations["Источник"].eq(source)].copy()
        data = data[~data["Операция"].str.contains("рисунк|график|Сохранение|Запись сводки", case=False, regex=True)]
        data = data.sort_values("Секунд").tail(6)
        if data.empty:
            ax.text(.5, .5, "Нет выбранных замеров", ha="center", transform=ax.transAxes)
        else:
            import textwrap
            labels = [textwrap.fill(value, 25) for value in data["Операция"]]
            bars = ax.barh(labels, data["Секунд"], color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
            ax.set_xlim(0, max(data["Секунд"].max() * 1.3, .01))
        ax.set(title=source, xlabel="Секунды")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Основные измеренные операции выбранных фрагментов\nОбъёмы и состав операций различаются; шкалы панелей независимы", fontsize=11)
    fig.tight_layout()
    return fig


def overview(downloads, preparation, selected):
    used = downloads[downloads["Используется"]] if not downloads.empty else downloads
    rows = [{"Этап": "Загрузка по сети", "Секунд": used["Секунд"].sum(min_count=1),
             "Охват": "Накопленные затраты всех успешных DONE используемых наборов, включая повторы; несколько сеансов"},
            {"Этап": "Подготовка", "Секунд": preparation["Секунд"].sum(min_count=1),
             "Охват": "Только операции с сохранённым временем; не весь этап подготовки"}]
    execution = execution_rows(selected)
    joins = execution[execution.source.eq("Сравнение") & execution.stage.eq("Соединение оценок")]
    rows.append({"Этап": "Совместное использование данных", "Секунд": interval_seconds(joins),
                 "Охват": "JOIN результатов в выбранном фрагменте сравнения"})
    for source in SOURCES:
        part = execution[execution.source.eq(source)]
        if source == "Сравнение":
            part = part[~part.stage.eq("Соединение оценок")]
        rows.append({"Этап": f"Анализ: {source}", "Секунд": interval_seconds(part),
                     "Охват": "Объединение измеренных интервалов выбранного фрагмента; не полное время метода"})
    table = pd.DataFrame(rows)
    table["Статус"] = table["Секунд"].notna().map({True: "Есть замеры, охват ограничен", False: "Нет сохранённого замера"})
    return table


def compact_analysis(logs, selected, start="2024-01-01", stop="2026-10-01"):
    """Небольшая таблица конкретных операций; отдельные источники сохраняются для проверки."""
    history = execution_rows(logs)
    current = execution_rows(selected)
    rows, provenance = [], []

    def add(method, operation, volume, part, phase):
        rows.append({"Подход": method, "Операция": operation, "Объём": volume,
                     "Секунд": interval_seconds(part), "Группа": phase})
        provenance.append(part.assign(report_operation=operation))

    # Эти операции выполнены один раз по разделам в первых фрагментах журналов.
    windows = history[history.source.eq("Расчётный") & history.fragment.eq(1)
                      & history.stage.eq("Окна: чтение, расчёт и запись")]
    features = history[history.source.eq("ML") & history.fragment.eq(1)
                       & history.stage.eq("Чтение цен, лаги и запись признаков")]
    for part in [windows, features]:
        if part.partition.duplicated().any():
            raise ValueError("В выбранной подготовке повторяются разделы: необходимо уточнить выбор записей")
    add("Расчётный", "Построение окон", f"2020–2026; {windows.partition.nunique()} мес.", windows, "Подготовка к анализу")
    add("ML", "Подготовка ценовых признаков", f"2020–2026; {features.partition.nunique()} мес.", features, "Подготовка к анализу")

    # Исторические измерения увеличенной выборки, отдельно от применения 04.12.
    models = ["size_100000/trend/gmm_diag", "size_100000/vol/gmm_diag"]
    fits = history[history.source.eq("ML") & history.stage.eq("Обучение модели")
                   & history.model.isin(models) & history.end.between(
                       pd.Timestamp("2026-11-29T11:01:00Z"), pd.Timestamp("2026-11-29T11:02:00Z"))]
    if fits.model.duplicated().any():
        raise ValueError("Несколько обучений одной модели: уточните исторический интервал")
    # Полное обучение двух задач показывается только при наличии обоих замеров.
    training = fits if set(fits.model) == set(models) else fits.iloc[:0]
    add("ML", "Обучение двух моделей", "96 920 окон на задачу", training, "Подготовка к анализу")

    calculated = current[current.source.eq("Расчётный") & current.stage.eq("Сохранение состояний")].copy()
    dates = pd.to_datetime(calculated.partition, errors="coerce")
    calculated = calculated[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(stop))]
    ml = current[current.source.eq("ML") & current.stage.eq("Чтение, применение и запись состояний ML")
                 & current.model.isin(["base/trend", "base/vol"])].copy()
    dates = pd.to_datetime(ml.partition.astype(str).str[:7], format="%Y-%m", errors="coerce")
    ml = ml[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(stop))]
    if calculated.partition.duplicated().any() or ml.duplicated(["model", "partition"]).any():
        raise ValueError("Повторные месяцы применения: уточните выбранный фрагмент")
    add("Расчётный", "Применение правил и запись", f"2024–2026; {calculated.partition.nunique()} мес.", calculated, "Применение")
    add("ML", "Применение двух моделей и запись", f"2024–2026; {ml.partition.nunique()} мес.", ml, "Применение")
    # Различный охват не должен незаметно превратиться в сравнение скоростей.
    calc_months = set(calculated.partition.astype(str).str[:7])
    for model in ["base/trend", "base/vol"]:
        if set(ml.loc[ml.model.eq(model), "partition"].astype(str).str[:7]) != calc_months:
            raise ValueError("Периоды применения не совпадают: выберите сопоставимые фрагменты")
    audit = pd.concat(provenance, ignore_index=True)
    return pd.DataFrame(rows), audit


def plot_compact_methods(table):
    import textwrap
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, phase in zip(axes, ["Подготовка к анализу", "Применение"]):
        data = table[table["Группа"].eq(phase)].dropna(subset=["Секунд"])
        if data.empty:
            ax.text(.5, .5, "Нет сохранённых замеров", ha="center", transform=ax.transAxes)
        else:
            labels = [textwrap.fill(label, 23) for label in data["Операция"]]
            colors = ["#397c91" if method == "Расчётный" else "#bd774b" for method in data["Подход"]]
            bars = ax.barh(labels, data["Секунд"], color=colors, height=.56)
            ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=10)
            ax.set_xlim(0, max(data["Секунд"].max() * 1.3, .1))
            ax.invert_yaxis()
        subtitle = "разные операции и объёмы" if phase == "Подготовка к анализу" else "январь 2024 — сентябрь 2026"
        ax.set(title=f"{phase}\n{subtitle}", xlabel="Секунды")
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, labelsize=9)
    return fig


def save_compact_report(output_dir, downloads, preparation_table, analysis_table, figures):
    """Сохраняем готовые таблицы и графики, не повторяя вычисления методов."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    used = downloads.loc[downloads["Используется"]]
    download_table = used[["Набор", "Акций", "Операций DONE", "Повторных DONE", "Часов"]].rename(
        columns={"Операций DONE": "Успешных операций", "Повторных DONE": "Дополнительных загрузок"})
    application = analysis_table[analysis_table["Группа"].eq("Применение")]
    prep_seconds = preparation_table.loc[preparation_table["Этап"].eq("Подготовка"), "Секунд"].sum(min_count=1)
    join_seconds = preparation_table.loc[preparation_table["Этап"].eq("Совместное использование"), "Секунд"].sum(min_count=1)
    summary = pd.DataFrame([
        {"Этап": "Скачивание", "Время": f"{used['Часов'].sum(min_count=1):.2f} ч", "Охват": "Успешные операции с положительным числом строк"},
        {"Этап": "Подготовка", "Время": f"{prep_seconds:.2f} с", "Охват": "Сохранённые COPY основных наборов"},
        {"Этап": "Соединение результатов", "Время": f"{join_seconds:.2f} с", "Охват": "33 месяца; часть сравнения"}
    ] + [{"Этап": f"Применение: {row['Подход']}", "Время": f"{row['Секунд']:.2f} с",
          "Охват": "2024–2026; две задачи; готовые входные таблицы"} for _, row in application.iterrows()])
    for name, table in {"downloads": download_table, "preparation": preparation_table,
                        "analysis": analysis_table.drop(columns="Группа"), "summary": summary}.items():
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8")
    for name, figure in figures.items():
        figure.savefig(output_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        figure.savefig(output_dir / f"{name}.svg", bbox_inches="tight")
    return summary


def plot_method_phase(table, phase):
    """Отдельный график подготовки или применения в общей палитре проекта."""
    import textwrap
    data = table[table["Группа"].eq(phase)].dropna(subset=["Секунд"])
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    if data.empty:
        ax.text(.5, .5, "Нет сохранённых замеров", ha="center", transform=ax.transAxes)
    else:
        labels = [textwrap.fill(label, 30) for label in data["Операция"]]
        colors = ["#2563EB" if method == "Расчётный" else "#8B5CF6" for method in data["Подход"]]
        bars = ax.barh(labels, data["Секунд"], color=colors, height=.55)
        ax.bar_label(bars, fmt="%.2f", padding=5)
        ax.set_xlim(0, max(data["Секунд"].max() * 1.2, .1))
        ax.invert_yaxis()
    title = "Подготовка методов к анализу" if phase == "Подготовка к анализу" else "Применение методов: январь 2024 — сентябрь 2026"
    ax.set(title=title, xlabel="Секунды")
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    return fig
