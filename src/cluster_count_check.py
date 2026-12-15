"""Число компонентов GMM: силуэт и устойчивость при независимых случайных стартах."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

import clustering as ml
from analysis_data import timed, write_json
from stability_ensemble import evaluate
from volatility_group_stability import GroupCollector, save_summary

TASK_NAMES = {"trend": "Тренды", "vol": "Волатильность"}


def compare_cluster_counts(train, validation, selected, config, run_dir, n_runs=20,
                           return_candidates=False):
    folder = Path(run_dir) / "cluster_count_check"
    indices = np.unique(np.linspace(0, len(validation)-1,
                        min(config.silhouette_limit, len(validation))).astype(int))
    if len(indices) <= 5:
        raise ValueError("Недостаточно окон для сравнения k=2..5")
    rows, all_runs, all_pairs, candidates = [], [], [], {}
    with redirect_stdout(StringIO()):
        from sklearn.base import clone
        from sklearn.metrics import silhouette_score
        for kind in TASK_NAMES:
            artifact = selected[kind]
            if artifact["algorithm"] != "gmm_diag" or artifact["metrics"]["train_rows"] != len(train):
                raise ValueError("Нужны выбранные GMM и фактическая окончательная выборка")
            x_train = artifact["transform"].transform(train)
            x_validation = artifact["transform"].transform(validation)
            for k in (2, 3, 4, 5):
                template = clone(artifact["model"]).set_params(n_components=k)
                collector = GroupCollector(train, validation, x_train, config) if kind == "vol" and k == 3 else None
                with timed("Проверка числа групп и ансамбля стартов", folder, task=kind, groups=k):
                    summary, runs, pairs, first, labels = evaluate(
                        template, x_train, x_validation, config, n_runs, on_run=collector)
                    represented = len(np.unique(labels[indices]))
                    silhouette = (float(silhouette_score(x_validation[indices], labels[indices]))
                                  if represented == k else float("nan"))
                if represented != k:
                    note = f"Силуэт не определён: в подвыборке {represented} из {k} групп"
                    runs.loc[runs.seed.eq(config.seed), "warnings"] = runs.loc[
                        runs.seed.eq(config.seed), "warnings"].map(lambda old: "; ".join(filter(None, [old, note])))
                rows.append({"Задача": TASK_NAMES[kind], "Групп": k,
                             "Силуэт первого старта": silhouette,
                             "Меньшая группа первого старта, %": float(runs.iloc[0].min_group_pct),
                             "Запусков": summary["n_runs"], "Пар ARI": summary["n_pairs"],
                             "ARI: среднее": summary["ari_mean"], "ARI: стандартное отклонение": summary["ari_std"],
                             "ARI: минимум": summary["ari_min"], "Сошлось запусков": summary["converged_runs"]})
                all_runs.append(runs.assign(task=kind, k=k))
                all_pairs.append(pairs.assign(task=kind, k=k))
                if k in (2, 3):
                    candidates[kind, k] = first
                if collector is not None:
                    save_summary(collector.rows, run_dir)
            del x_train, x_validation
        comparison = pd.DataFrame(rows)
        runs = pd.concat(all_runs, ignore_index=True)
        pairs = pd.concat(all_pairs, ignore_index=True)
        ml.save_table(comparison, folder, "cluster_count_comparison")
        ml.save_table(runs, folder, "cluster_count_runs")
        ml.save_table(pairs, folder, "cluster_count_pairwise_ari")
        write_json(folder / "experiment_meta.json", {
            "counts": [2, 3, 4, 5], "seeds": list(range(config.seed, config.seed+int(n_runs))),
            "train_rows": len(train), "validation_rows": len(validation),
            "silhouette_indices": indices.tolist(), "silhouette_seed": config.seed,
            "ari_std_ddof": 1, "test_used": False, "training_only_transform": True,
            "train_keys_hash": ml._digest(pd.util.hash_pandas_object(
                train[["ticker", "window_end"]], index=False).astype(str).tolist()),
            "validation_keys_hash": ml._digest(pd.util.hash_pandas_object(
                validation[["ticker", "window_end"]], index=False).astype(str).tolist()),
        })
    return (comparison, runs, candidates) if return_candidates else (comparison, runs)


def show_table(comparison, runs):
    from IPython.display import display
    visible = comparison[["Задача", "Групп", "Силуэт первого старта",
                          "Меньшая группа первого старта, %", "ARI: среднее",
                          "ARI: стандартное отклонение", "ARI: минимум"]]
    formats = {c: "{:.4f}" for c in visible if c.startswith(("ARI", "Силуэт", "Меньшая группа"))}
    display(visible.style.format(formats, na_rep="Не определён"))
    problem = comparison.loc[comparison["Сошлось запусков"].lt(comparison["Запусков"]), ["Задача", "Групп"]]
    if not problem.empty:
        print("Есть несошедшиеся запуски; ARI требует осторожной интерпретации.")
        display(problem)
    notes = runs.loc[runs.warnings.str.len().gt(0), ["task", "k", "seed", "warnings"]]
    if not notes.empty:
        display(notes.groupby(["task", "k"]).size().rename("Запусков с замечаниями").reset_index())
        print("Подробности сохранены в cluster_count_check/tables/cluster_count_runs.csv")
