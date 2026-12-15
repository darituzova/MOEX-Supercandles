"""Размеры и профили трёх компонентов в той же серии случайных стартов GMM."""
from pathlib import Path

import numpy as np
import pandas as pd

import clustering as ml


class GroupCollector:
    """Сопоставление по рангу медианы V на обучении, без перестановки по валидации."""

    def __init__(self, train, validation, x_train, config):
        self.train = train
        self.validation = validation
        self.x_train = x_train
        self.config = config
        self.rows = []

    def __call__(self, model, validation_labels, seed):
        train_labels = ml._predict(model, self.x_train, self.config.threads)
        profile = ml.profiles(self.train, train_labels, "vol")
        _, interpretable, note = ml.interpret(profile, "vol")
        ordered = profile.sort_values(["median_volatility", "cluster"], na_position="last")
        values = self.validation.volatility.to_numpy(dtype=float)
        for rank, row in enumerate(ordered.itertuples(index=False), start=1):
            mask = validation_labels == row.cluster
            n = int(mask.sum())
            train_n = int(row.n) if pd.notna(row.n) else 0
            self.rows.append(dict(
                seed=int(seed), rank=rank, component=int(row.cluster),
                train_n=train_n, train_share_pct=100*train_n/len(self.train),
                train_median_v_pct=100*row.median_volatility,
                validation_n=n, validation_share_pct=100*n/len(values),
                validation_median_v_pct=float(100*np.median(values[mask])) if n else np.nan,
                interpretable=bool(interpretable), converged=bool(model.converged_), note=note))


def save_summary(rows, run_dir):
    raw = pd.DataFrame(rows)
    if raw.empty:
        raise ValueError("Нет профилей повторных запусков: выполните сравнение k=2..5 заново")
    summary = raw.groupby("rank", sort=True).agg(
        runs=("seed", "nunique"),
        share_mean=("validation_share_pct", "mean"),
        share_std=("validation_share_pct", "std"),
        share_min=("validation_share_pct", "min"),
        share_max=("validation_share_pct", "max"),
        n_min=("validation_n", "min"), n_max=("validation_n", "max"),
        train_v_min=("train_median_v_pct", "min"), train_v_max=("train_median_v_pct", "max"),
        validation_v_min=("validation_median_v_pct", "min"),
        validation_v_max=("validation_median_v_pct", "max"),
        empty_train_runs=("train_n", lambda x: int(x.eq(0).sum())),
        empty_validation_runs=("validation_n", lambda x: int(x.eq(0).sum())),
    ).reset_index()
    folder = Path(run_dir) / "volatility_group_stability"
    ml.save_table(raw, folder, "group_runs")
    ml.save_table(summary, folder, "group_summary")
    return summary, raw


def show_summary(run_dir):
    from IPython.display import display

    folder = Path(run_dir) / "volatility_group_stability" / "tables"
    summary = pd.read_csv(folder / "group_summary.csv")
    raw = pd.read_csv(folder / "group_runs.csv")
    labels = {1: "1: меньшая медиана V", 2: "2: средняя медиана V", 3: "3: большая медиана V"}
    visible = pd.DataFrame({
        "Группа по обучающей медиане V": summary["rank"].map(labels),
        "Доля на валидации: среднее, %": summary.share_mean,
        "Доля: ст. откл., п.п.": summary.share_std,
        "Доля: минимум, %": summary.share_min,
        "Доля: максимум, %": summary.share_max,
        "Окон: минимум–максимум": [f"{a}–{b}" for a, b in zip(summary.n_min, summary.n_max)],
        "Медиана V обучения: мин.–макс., %": [f"{a:.4f}–{b:.4f}" for a, b in zip(summary.train_v_min, summary.train_v_max)],
        "Медиана V валидации: мин.–макс., %": [f"{a:.4f}–{b:.4f}" for a, b in zip(summary.validation_v_min, summary.validation_v_max)],
    })
    display(visible.style.format({c: "{:.4f}" for c in visible if c.startswith("Доля")}, na_rep="—"))
    runs = raw.drop_duplicates("seed")
    print(f"Правила интерпретации выполнены: {int(runs.interpretable.sum())} из {len(runs)} запусков. "
          f"Сошлись: {int(runs.converged.sum())} из {len(runs)}.")
    missing = summary.loc[summary.empty_train_runs.gt(0) | summary.empty_validation_runs.gt(0),
                          ["rank", "empty_train_runs", "empty_validation_runs"]]
    if not missing.empty:
        print("Есть пустые группы: медиана V для них не определена и не включена в диапазон.")
        display(missing)
