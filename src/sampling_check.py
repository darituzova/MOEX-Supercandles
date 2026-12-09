"""Проверка долей расчётных состояний до и после систематического отбора."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

import clustering as ml


STATES = [
    ("Тренды", "Нисходящий", "down"),
    ("Тренды", "Нет выраженного тренда", "flat"),
    ("Тренды", "Восходящий", "up"),
    ("Тренды", "Все направленные", "directed"),
    ("Волатильность", "Низкая", "low"),
    ("Волатильность", "Средняя", "medium"),
    ("Волатильность", "Высокая", "high"),
]


def _thresholds(state_meta):
    values = tuple(float(state_meta[key]) for key in
                   ("trend_threshold", "volatility_lower", "volatility_upper"))
    d, low, high = values
    if not np.isfinite(values).all() or not (0 < d <= 1 and 0 < low < high):
        raise ValueError("Некорректные границы расчётных состояний")
    return values


def _sample_counts(frame, thresholds):
    d, low, high = thresholds
    if frame.empty or not np.isfinite(frame[["direction", "volatility"]].to_numpy()).all():
        raise ValueError("Пустая подвыборка или отсутствуют конечные D/V")
    direction, volatility = frame.direction, frame.volatility
    result = dict(total=len(frame), down=int(direction.le(-d).sum()),
                  flat=int((direction.gt(-d) & direction.lt(d)).sum()),
                  up=int(direction.ge(d).sum()), low=int(volatility.lt(low).sum()),
                  medium=int((volatility.ge(low) & volatility.lt(high)).sum()),
                  high=int(volatility.ge(high).sum()))
    result["directed"] = result["down"] + result["up"]
    return result


def _full_counts(con, view, start, stop, news, thresholds):
    d, low, high = thresholds
    eligible = "feature_eligible" if view == "ml_extended" else "eligible"
    predicate = f"{eligible} AND {ml.period_condition(start, stop)}"
    if news:
        predicate += " AND news_all IS NOT NULL AND news_company IS NOT NULL"
    conditions = {
        "down": f"direction <= {-d!r}",
        "flat": f"direction > {-d!r} AND direction < {d!r}",
        "up": f"direction >= {d!r}", "low": f"volatility < {low!r}",
        "medium": f"volatility >= {low!r} AND volatility < {high!r}",
        "high": f"volatility >= {high!r}",
    }
    counters = ", ".join(f"count(*) FILTER(WHERE {test}) AS {key}"
                         for key, test in conditions.items())
    result = con.sql(f"SELECT count(*) AS total, {counters} FROM {view} WHERE {predicate}").df().iloc[0].to_dict()
    result = {key: int(value) for key, value in result.items()}
    if (not result["total"] or sum(result[k] for k in ("down", "flat", "up")) != result["total"]
            or sum(result[k] for k in ("low", "medium", "high")) != result["total"]):
        raise ValueError("Полный набор пуст или содержит окна без расчётных состояний")
    result["directed"] = result["down"] + result["up"]
    return result


def _compare(con, specs, state_meta):
    thresholds = _thresholds(state_meta)
    full_cache, rows = {}, []
    for name, frame, view, start, stop, news in specs:
        key = (view, start, stop, news)
        if key not in full_cache:
            full_cache[key] = _full_counts(con, *key, thresholds)
        full = full_cache[key]
        sample = _sample_counts(frame, thresholds)
        for task, label, state in STATES:
            before = 100 * full[state] / full["total"]
            after = 100 * sample[state] / sample["total"]
            rows.append({"Выборка": name, "Период": f"{start} — {stop} (не включая)",
                         "Задача": task, "Состояние": label,
                         "Всего пригодных окон": full["total"], "Окон в подвыборке": sample["total"],
                         "До отбора, %": before, "После отбора, %": after,
                         "Разница, п.п.": after - before})
    return pd.DataFrame(rows)


def check_base(con, price_files, initial_train, algorithm_train, final_train,
               validation, config, state_meta, run_dir):
    """Сравнить фактически использованные выборки с полным набором их периода."""
    view = "sampling_price_features"
    ml.open_features(con, price_files, view)
    pilot_indices = np.unique(np.linspace(
        0, len(initial_train) - 1, min(config.pilot_limit, len(initial_train))).astype(int))
    training = (view, config.train_start, config.train_stop, False)
    specs = [
        ("Пробный замер", initial_train.iloc[pilot_indices], *training),
        ("Сравнение алгоритмов", algorithm_train, *training),
        ("Окончательное обучение", final_train, *training),
        ("Валидация", validation, view, config.train_stop, config.validation_stop, False),
    ]
    result = _compare(con, specs, state_meta)
    with redirect_stdout(StringIO()):
        ml.save_table(result, Path(run_dir) / "sampling_check", "base_sampling_check")
    return result


def check_extended(con, extended_files, config, state_meta, run_dir, comparison):
    """Воспроизвести детерминированный отбор без обучения расширенных моделей."""
    ml.open_features(con, extended_files, "ml_extended")
    limit = config.extended_limit
    adaptive = Path(run_dir) / "effective_training_limit.json"
    if adaptive.exists():
        limit = min(limit, json.loads(adaptive.read_text(encoding="utf-8"))["effective_limit"])
    specs = []
    for news, variant, label in [
        (False, "extended_full", "Доп. признаки без новостей"),
        (True, "extended_news", "Общие новостные окна"),
    ]:
        for stage, start, stop, cap in [
            ("обучение", config.train_start, config.train_stop, limit),
            ("валидация", config.train_stop, config.validation_stop, config.validation_limit),
        ]:
            sample = ml.sample_windows(con, start, stop, cap, "ml_extended", news=news)
            metric = "train_rows" if stage == "обучение" else "validation_rows"
            actual = set(comparison.loc[comparison.variant.eq(variant), metric].astype(int))
            if actual != {len(sample)}:
                raise ValueError(f"Восстановленная выборка не соответствует моделям: {label}, {stage}")
            specs.append((f"{label}: {stage}", sample, "ml_extended", start, stop, news))
    result = _compare(con, specs, state_meta)
    with redirect_stdout(StringIO()):
        ml.save_table(result, Path(run_dir) / "sampling_check", "extended_sampling_check")
    return result


def show_table(result):
    from IPython.display import display
    for task in ("Тренды", "Волатильность"):
        print(task)
        table = result.loc[result["Задача"].eq(task)].drop(columns=["Задача", "Период"])
        display(table.style.format({"До отбора, %": "{:.3f}", "После отбора, %": "{:.3f}",
                                    "Разница, п.п.": "{:+.3f}"}))
