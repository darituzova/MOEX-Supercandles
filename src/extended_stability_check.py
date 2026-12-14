"""Повторное обучение расширенных GMM без изменения основных моделей."""
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import clustering as ml


VARIANTS = {
    "extended_full": "Доп. признаки без новостей: 2024–2026",
    "price_news_control": "Только цены: общие окна",
    "extended_news_control": "Доп. признаки без новостей: общие окна",
    "extended_news": "Доп. признаки и новости: общие окна",
}
TASKS = {"trend": "Тренды", "vol": "Волатильность"}


def _verify_inputs(artifact, train, validation, config):
    """Сверить повторно отобранные окна с подписью исходного обучения."""
    kind = artifact["kind"]
    transform = artifact["transform"]
    if artifact["algorithm"] != "gmm_diag" or artifact["config"] != asdict(config):
        raise ValueError("Параметры расширенной модели не соответствуют текущему эксперименту")
    representation = {"trend_representation": ml.FeatureTransform(kind).representation} if kind == "trend" else {}
    expected = ml._digest(dict(
        code=ml.CODE_VERSION, interpretation_version=2, config=asdict(config),
        kind=kind, algorithm=artifact["algorithm"], **representation,
        extra=transform.extra, news=transform.news, repeat=False,
        train=train[["ticker", "window_end"]].astype(str).values.tolist(),
        validation=validation[["ticker", "window_end"]].astype(str).values.tolist(),
        values=hashlib.sha256(pd.util.hash_pandas_object(
            pd.concat([train, validation], ignore_index=True)[
                transform.columns + ["direction", "volatility"]], index=False
        ).values.tobytes()).hexdigest(),
    ))
    if expected != artifact["signature"]:
        raise ValueError("Состав или значения выборок изменились после обучения расширенной модели")


def review_stability(con, files, config, run_dir, n_runs=20):
    """Ансамбли независимых стартов на одинаковой валидации; основные модели сохраняются."""
    import joblib
    from stability_ensemble import evaluate

    run_dir = Path(run_dir)
    artifacts = joblib.load(run_dir / "extended_selected.joblib")
    ml.open_features(con, files, "ml_extended")
    limit = config.extended_limit
    adaptive = run_dir / "effective_training_limit.json"
    if adaptive.exists():
        limit = min(limit, json.loads(adaptive.read_text(encoding="utf-8"))["effective_limit"])
    samples = {}
    for news in (False, True):
        samples[news] = (
            ml.sample_windows(con, config.train_start, config.train_stop, limit, "ml_extended", news),
            ml.sample_windows(con, config.train_stop, config.validation_stop,
                              config.validation_limit, "ml_extended", news),
        )
    rows, all_runs, all_pairs = [], [], []
    folder = run_dir / "extended_stability_check"
    for variant in VARIANTS:
        train, validation = samples[variant != "extended_full"]
        for kind in TASKS:
            artifact = artifacts[variant][kind]
            _verify_inputs(artifact, train, validation, config)
            transform = artifact["transform"]
            with ml.timed("Ансамбль стартов расширенной модели", folder, variant=variant, task=kind):
                x_train, x_validation = transform.transform(train), transform.transform(validation)
                summary, runs, pairs, _, _ = evaluate(
                    artifact["model"], x_train, x_validation, config, n_runs)
            rows.append(dict(variant=variant, task=kind, train_rows=len(train),
                             validation_rows=len(validation), semantic_ok=bool(artifact["metrics"]["semantic_ok"]),
                             **summary))
            all_runs.append(runs.assign(variant=variant, task=kind))
            all_pairs.append(pairs.assign(variant=variant, task=kind))
            del x_train, x_validation
    result = pd.DataFrame(rows)
    runs = pd.concat(all_runs, ignore_index=True)
    pairs = pd.concat(all_pairs, ignore_index=True)
    with redirect_stdout(StringIO()):
        ml.save_table(result, folder, "extended_stability")
        ml.save_table(runs, folder, "extended_stability_runs")
        ml.save_table(pairs, folder, "extended_stability_pairwise_ari")
        from analysis_data import write_json
        write_json(folder / "experiment_meta.json", {
            "seeds": list(range(config.seed, config.seed+int(n_runs))),
            "ari_std_ddof": 1, "test_used": False, "training_only_transform": True})
    return result


def show_table(result):
    from IPython.display import display
    table = result.copy()
    table["variant"] = table.variant.map(VARIANTS)
    table["task"] = table.task.map(TASKS)
    table = table[["variant", "task", "ari_mean", "ari_std", "ari_min"]].rename(columns={
        "variant": "Вариант", "task": "Задача", "ari_mean": "ARI: среднее",
        "ari_std": "ARI: стандартное отклонение", "ari_min": "ARI: минимум"})
    display(table.style.format({c: "{:.4f}" for c in table if c.startswith("ARI:")}))
    # Детальные предупреждения сохраняются в extended_stability_runs, без вывода всех повторов.
    problem = result.loc[result.converged_runs.lt(result.n_runs), ["variant", "task", "converged_runs", "n_runs"]]
    if not problem.empty:
        display(problem.rename(columns={"variant": "Несходимость: вариант", "task": "Задача",
                                        "converged_runs": "Сошлось", "n_runs": "Всего"}))
