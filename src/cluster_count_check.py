"""Сравнение числа компонентов GMM на обучающей и валидационной выборках."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd
from IPython.display import display

import clustering as ml
from analysis_data import timed, write_json

TASK_NAMES = {"trend": "Тренды", "vol": "Волатильность"}


def compare_cluster_counts(train, validation, selected, config, run_dir):
    """Обучить отдельные варианты k=2..5; основные модели selected не изменяются."""
    run_dir = Path(run_dir)
    with redirect_stdout(StringIO()):
        import numpy as np
        from sklearn.base import clone
        from sklearn.metrics import adjusted_rand_score, silhouette_score

        CLUSTER_COUNTS = (2, 3, 4, 5)
        COUNT_CHECK_SEEDS = (config.seed, config.seed + 1)
        COUNT_CHECK_DIR = run_dir / "cluster_count_check"
        assert len(validation) >= 2, "Недостаточно валидационных окон"
        count_check_indices = np.unique(np.linspace(
            0, len(validation) - 1, min(config.silhouette_limit, len(validation))).astype(int))
        assert len(count_check_indices) > max(CLUSTER_COUNTS), "Слишком мало окон для силуэта"
        count_check_runs, count_check_rows = [], []

        for kind in ["trend", "vol"]:
            artifact = selected[kind]
            assert artifact["algorithm"] == "gmm_diag", "Проверка рассчитана на GaussianMixture"
            assert artifact["metrics"]["train_rows"] == len(train)
            # Используем преобразование основной модели, уже обученное на том же train.
            x_train = artifact["transform"].transform(train)
            x_validation = artifact["transform"].transform(validation)
            for k in CLUSTER_COUNTS:
                repeated_labels, silhouettes, smallest_groups, converged = [], [], [], []
                for seed in COUNT_CHECK_SEEDS:
                    candidate = clone(artifact["model"]).set_params(n_components=k, random_state=seed)
                    with timed("Проверка числа групп GMM", COUNT_CHECK_DIR, task=kind, groups=k, seed=seed):
                        candidate, fit_notes = ml._fit(candidate, x_train, config)
                        labels = ml._predict(candidate, x_validation, config.threads)
                        sample_labels = labels[count_check_indices]
                        represented = len(np.unique(sample_labels))
                        # Если подвыборка не содержит все группы, не выдаём её оценку за оценку всех k групп.
                        score = (float(silhouette_score(x_validation[count_check_indices], sample_labels))
                                 if represented == k and k < len(sample_labels) else float("nan"))
                    sizes = np.bincount(labels, minlength=k)
                    notes = list(fit_notes)
                    if represented != k:
                        notes.append(f"В подвыборке силуэта представлены {represented} из {k} групп; метрика не определена")
                    if not candidate.converged_:
                        notes.append("Обучение не сошлось; сравнение требует осторожности")
                    repeated_labels.append(labels)
                    silhouettes.append(score)
                    smallest_groups.append(float(100 * sizes.min() / len(validation)))
                    converged.append(bool(candidate.converged_))
                    count_check_runs.append({
                        "task": kind, "k": k, "seed": seed, "train_rows": len(train),
                        "validation_rows": len(validation), "silhouette_rows": len(count_check_indices),
                        "silhouette": score, "silhouette_groups": represented,
                        "min_group_pct": smallest_groups[-1], "converged": bool(candidate.converged_),
                        "cluster_sizes": " / ".join(map(str, sizes)), "warnings": "; ".join(notes),
                    })
                count_check_rows.append({
                    "Задача": TASK_NAMES[kind], "Групп": k,
                    "Силуэт: запуск 1": silhouettes[0], "Силуэт: запуск 2": silhouettes[1],
                    "ARI двух запусков": float(adjusted_rand_score(*repeated_labels)),
                    "Меньшая группа: запуск 1, %": smallest_groups[0],
                    "Меньшая группа: запуск 2, %": smallest_groups[1],
                    "Оба запуска сошлись": all(converged),
                })
            del x_train, x_validation

        cluster_count_comparison = pd.DataFrame(count_check_rows)
        cluster_count_runs = pd.DataFrame(count_check_runs)
        ml.save_table(cluster_count_comparison, COUNT_CHECK_DIR, "cluster_count_comparison")
        ml.save_table(cluster_count_runs, COUNT_CHECK_DIR, "cluster_count_runs")
        write_json(COUNT_CHECK_DIR / "experiment_meta.json", {
            "counts": list(CLUSTER_COUNTS), "seeds": list(COUNT_CHECK_SEEDS),
            "train_rows": len(train), "validation_rows": len(validation),
            "silhouette_limit": config.silhouette_limit,
            "silhouette_indices": count_check_indices.tolist(),
            "train_keys_hash": ml._digest(pd.util.hash_pandas_object(
                train[["ticker", "window_end"]], index=False).astype(str).tolist()),
            "validation_keys_hash": ml._digest(pd.util.hash_pandas_object(
                validation[["ticker", "window_end"]], index=False).astype(str).tolist()),
            "model_parameters": {kind: selected[kind]["model"].get_params() for kind in ["trend", "vol"]},
            "training_only_transform": True, "test_used": False,
        })

    return cluster_count_comparison, cluster_count_runs


def show_table(cluster_count_comparison, cluster_count_runs):
    """Показать сводную таблицу и замечания при их наличии."""
    display(cluster_count_comparison.style.format({
        column: "{:.3f}" for column in cluster_count_comparison.columns
        if column.startswith(("Силуэт", "ARI", "Меньшая группа"))
    }, na_rep="Не определён"))
    notes = cluster_count_runs.loc[
        cluster_count_runs.warnings.str.len().gt(0), ["task", "k", "seed", "warnings"]]
    if not notes.empty:
        display(notes.rename(columns={
            "task": "Задача", "k": "Групп", "seed": "Случайный старт", "warnings": "Замечания"}))
