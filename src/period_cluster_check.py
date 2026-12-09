"""Профили основных кластеров и устойчивость повторов внутри трёх периодов."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

import clustering as ml


TASKS = {"trend": "Тренды", "vol": "Волатильность"}


def ari_from_counts(counts):
    """ARI по таблице сопряжённости без разворачивания миллионов меток."""
    n = sum(int(value) for value in counts.flat)
    if not n:
        return float("nan")
    if n == 1:
        return 1.0

    def pairs(values):
        return sum(int(v) * (int(v) - 1) // 2 for v in values)

    total_pairs = n * (n - 1) // 2
    cell_pairs = pairs(counts.flat)
    row_pairs = pairs(counts.sum(axis=1))
    column_pairs = pairs(counts.sum(axis=0))
    # Python int исключает переполнение при произведении больших счётчиков.
    numerator = 2 * (total_pairs * cell_pairs - row_pairs * column_pairs)
    denominator = total_pairs * (row_pairs + column_pairs) - 2 * row_pairs * column_pairs
    return numerator / denominator if denominator else 1.0


class ProfileAccumulator:
    """Компактные суммы профилей и таблица пар исходного/повторного разбиений."""
    def __init__(self):
        self.counts = np.zeros(3, dtype=np.int64)
        self.direction_sum = np.zeros(3, dtype=float)
        self.volatility_sum = np.zeros(3, dtype=float)
        self.directed_counts = np.zeros(3, dtype=np.int64)
        self.pairs = np.zeros((3, 3), dtype=np.int64)

    def update(self, labels, repeated_labels, direction, volatility, threshold):
        labels, repeated_labels = np.asarray(labels, dtype=int), np.asarray(repeated_labels, dtype=int)
        direction, volatility = np.asarray(direction, dtype=float), np.asarray(volatility, dtype=float)
        if not (labels.shape == repeated_labels.shape == direction.shape == volatility.shape):
            raise ValueError("Размеры меток и характеристик окон различаются")
        if not len(labels):
            return
        if (labels.min() < 0 or labels.max() > 2 or repeated_labels.min() < 0
                or repeated_labels.max() > 2):
            raise ValueError("Ожидаются три технических номера групп 0, 1, 2")
        if not (np.isfinite(direction).all() and np.isfinite(volatility).all()):
            raise ValueError("У пригодных окон отсутствуют конечные значения D или V")
        self.counts += np.bincount(labels, minlength=3)
        self.direction_sum += np.bincount(labels, weights=direction, minlength=3)
        self.volatility_sum += np.bincount(labels, weights=volatility, minlength=3)
        directed = np.abs(direction) >= threshold
        self.directed_counts += np.bincount(labels[directed], minlength=3)
        self.pairs += np.bincount(labels * 3 + repeated_labels, minlength=9).reshape(3, 3)

    def profile_rows(self, kind, period, mapping):
        rows = []
        total = int(self.counts.sum())
        for group in range(3):
            n = int(self.counts[group])
            rows.append({
                "Задача": TASKS[kind], "Период": period, "Группа": group,
                "Состояние": ml.LABELS[kind].get(mapping.get(group), "Не интерпретирована"),
                "Окон": n, "Доля группы, %": 100 * n / total if total else float("nan"),
                "Среднее D": self.direction_sum[group] / n if n else float("nan"),
                "Среднее V, %": 100 * self.volatility_sum[group] / n if n else float("nan"),
                "Расчётные направленные тренды, %": 100 * self.directed_counts[group] / n if n else float("nan"),
            })
        return rows


def review_periods(con, price_files, selected, train, validation, config, state_meta,
                   run_dir, prediction_coverage):
    """Два повтора обучаются только на train; проверочные признаки читаются порциями."""
    from sklearn.base import clone

    threshold = float(state_meta["trend_threshold"])
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Некорректная граница расчётного тренда")
    folder = Path(run_dir) / "period_cluster_check"
    periods = ["Обучение: 2020–2022, подвыборка", "Валидация: 2023, подвыборка",
               "Проверка: 2024–сентябрь 2026, все пригодные"]
    accumulators = {(kind, period): ProfileAccumulator() for kind in TASKS for period in periods}
    repeated_models, convergence = {}, {}

    def accumulate(frame, period, kind, matrix=None):
        artifact = selected[kind]
        if matrix is None:
            matrix = artifact["transform"].transform(frame)
        labels = ml._predict(artifact["model"], matrix, config.threads)
        repeated_labels = ml._predict(repeated_models[kind], matrix, config.threads)
        accumulators[kind, period].update(labels, repeated_labels,
                                         frame.direction, frame.volatility, threshold)

    for kind in TASKS:
        artifact = selected[kind]
        if artifact["algorithm"] != "gmm_diag" or artifact["metrics"]["train_rows"] != len(train):
            raise ValueError("Проверка требует основных GMM и использованной обучающей выборки")
        if artifact["feature_order"] != ml.RETURNS:
            raise ValueError("Для этой проверки нужны основные ценовые признаки")
        original = artifact["model"]
        repeated = clone(original).set_params(random_state=int(original.random_state) + 1)
        with ml.timed("Повтор основной модели для проверки периодов", folder, task=kind):
            matrix = artifact["transform"].transform(train)
            repeated, warnings = ml._fit(repeated, matrix, config)
        repeated_models[kind] = repeated
        convergence[kind] = dict(
            first=bool(original.converged_), repeat=bool(repeated.converged_),
            warnings="; ".join(filter(None, [artifact["metrics"].get("warnings", ""), *warnings])),
        )
        accumulate(train, periods[0], kind, matrix)
        accumulate(validation, periods[1], kind)
        del matrix

    ml.open_features(con, price_files, "period_check_features")
    columns = ", ".join([*ml.RETURNS, "direction", "volatility"])
    query = (f"SELECT {columns} FROM period_check_features WHERE eligible AND "
             f"{ml.period_condition(config.validation_stop, config.test_stop)}")
    with ml.timed("Профили и ARI на проверочном периоде", folder):
        reader = con.sql(query).fetch_record_batch(config.batch_rows)
        for batch in reader:
            frame = batch.to_pandas()
            # То же условие конечности ценовых признаков, что в основном применении.
            finite = np.isfinite(frame[ml.RETURNS].to_numpy(dtype=float)).all(axis=1)
            frame = frame.loc[finite]
            if not frame.empty:
                for kind in TASKS:
                    accumulate(frame, periods[2], kind)

    expected = prediction_coverage.set_index("task")
    profile_rows, stability_rows = [], []
    for kind in TASKS:
        for period in periods:
            accumulator = accumulators[kind, period]
            n = int(accumulator.counts.sum())
            if period == periods[2] and n != int(expected.loc[kind, "feature_eligible"]):
                raise ValueError("Число проверочных окон не совпадает с основным применением")
            profile_rows.extend(accumulator.profile_rows(kind, period, selected[kind]["mapping"]))
            info = convergence[kind]
            stability_rows.append({
                "Задача": TASKS[kind], "Период": period, "Окон": n,
                "ARI двух запусков": ari_from_counts(accumulator.pairs),
                "Оба запуска сошлись": info["first"] and info["repeat"],
                "Замечания": info["warnings"],
            })
    profiles, stability = pd.DataFrame(profile_rows), pd.DataFrame(stability_rows)
    with redirect_stdout(StringIO()):
        ml.save_table(profiles, folder, "profiles_by_period")
        ml.save_table(stability, folder, "stability_by_period")
    return profiles, stability


def show_tables(profiles, stability):
    from IPython.display import display
    print("Профили исходных групп по периодам")
    display(profiles.style.format({
        "Доля группы, %": "{:.3f}", "Среднее D": "{:.3f}", "Среднее V, %": "{:.3f}",
        "Расчётные направленные тренды, %": "{:.3f}",
    }, na_rep="—"))
    print("Устойчивость к двум случайным стартам внутри каждого периода")
    display(stability.style.format({"ARI двух запусков": "{:.3f}"}, na_rep="—"))
