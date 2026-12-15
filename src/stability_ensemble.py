"""Независимые случайные старты и попарная оценка устойчивости на фиксированных окнах."""
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

import clustering as ml
from period_cluster_check import ari_from_counts


def pairwise_summary(labels, seeds):
    """Межпарное стандартное отклонение (ddof=1), не стандартная ошибка среднего."""
    if len(labels) < 2 or len(labels) != len(seeds):
        raise ValueError("Нужны хотя бы два разбиения и соответствующие им старты")
    arrays = [np.asarray(value, dtype=np.int64) for value in labels]
    if not len(arrays[0]) or any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Разбиения должны описывать один непустой набор объектов")
    if any(np.any(a < 0) for a in arrays):
        raise ValueError("Номера кластеров должны быть неотрицательными")
    k = max(int(a.max()) for a in arrays) + 1
    rows = []
    for i, j in combinations(range(len(arrays)), 2):
        counts = np.bincount(arrays[i] * k + arrays[j], minlength=k * k).reshape(k, k)
        rows.append({"seed_1": int(seeds[i]), "seed_2": int(seeds[j]),
                     "ari": ari_from_counts(counts)})
    pairs = pd.DataFrame(rows)
    scores = pairs.ari.to_numpy(dtype=float)
    return dict(n_runs=len(arrays), n_pairs=len(rows), ari_mean=float(scores.mean()),
                ari_std=float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
                ari_min=float(scores.min())), pairs


def evaluate(model, x_train, x_validation, config, n_runs=20, on_run=None):
    """Каждый запуск — новая копия модели; входная модель и преобразования не меняются."""
    from sklearn.base import clone

    if isinstance(n_runs, bool) or not isinstance(n_runs, (int, np.integer)) or n_runs < 2:
        raise ValueError("Число запусков должно быть целым и не меньше двух")
    seeds = [int(config.seed) + i for i in range(int(n_runs))]
    labels, rows, first_model = [], [], None
    for seed in seeds:
        candidate = clone(model).set_params(random_state=seed)
        started = perf_counter()
        candidate, notes = ml._fit(candidate, x_train, config)
        seconds = perf_counter() - started
        predicted = np.asarray(ml._predict(candidate, x_validation, config.threads), dtype=np.int64)
        if on_run is not None:
            on_run(candidate, predicted, seed)
        sizes = np.bincount(predicted, minlength=int(candidate.n_components))
        labels.append(predicted)
        rows.append(dict(seed=seed, converged=bool(candidate.converged_), fit_seconds=seconds,
                         min_group_pct=float(100 * sizes.min() / len(predicted)),
                         cluster_sizes=" / ".join(map(str, sizes)), warnings="; ".join(notes)))
        if first_model is None:
            first_model = candidate
    summary, pairs = pairwise_summary(labels, seeds)
    runs = pd.DataFrame(rows)
    summary["converged_runs"] = int(runs.converged.sum())
    # ARI включает все запуски; несходимость не скрывается отбором удачных повторов.
    return summary, runs, pairs, first_model, labels[0]
