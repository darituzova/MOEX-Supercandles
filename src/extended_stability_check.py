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


def review_stability(con, files, config, run_dir):
    """Сравнить сохранённую модель и её копию с другим random_state на тех же окнах."""
    import joblib
    from sklearn.base import clone
    from sklearn.metrics import adjusted_rand_score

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
    rows = []
    folder = run_dir / "extended_stability_check"
    for variant in VARIANTS:
        train, validation = samples[variant != "extended_full"]
        for kind in TASKS:
            artifact = artifacts[variant][kind]
            _verify_inputs(artifact, train, validation, config)
            original = artifact["model"]
            first_seed = original.get_params()["random_state"]
            if first_seed != config.seed:
                raise ValueError("Неожиданный случайный старт исходной модели")
            repeated = clone(original).set_params(random_state=config.seed + 1)
            transform = artifact["transform"]
            with ml.timed("Повтор расширенной модели", folder, variant=variant, task=kind):
                x_train, x_validation = transform.transform(train), transform.transform(validation)
                first_labels = ml._predict(original, x_validation, config.threads)
                started = perf_counter()
                repeated, warnings = ml._fit(repeated, x_train, config)
                fit_seconds = perf_counter() - started
                repeat_labels = ml._predict(repeated, x_validation, config.threads)
                ari = float(adjusted_rand_score(first_labels, repeat_labels))
            notes = [artifact["metrics"].get("warnings", ""), *warnings]
            first_converged = bool(original.converged_)
            repeat_converged = bool(repeated.converged_)
            if not (first_converged and repeat_converged):
                notes.append("Один из запусков не сошёлся; ARI требует осторожной интерпретации")
            rows.append(dict(
                variant=variant, task=kind, train_rows=len(train), validation_rows=len(validation),
                stability_ari=ari, first_seed=first_seed, repeat_seed=config.seed + 1,
                first_converged=first_converged, repeat_converged=repeat_converged,
                semantic_ok=bool(artifact["metrics"]["semantic_ok"]),
                repeat_fit_seconds=fit_seconds, warnings="; ".join(note for note in notes if note),
            ))
            del x_train, x_validation, repeated
    result = pd.DataFrame(rows)
    with redirect_stdout(StringIO()):
        ml.save_table(result, folder, "extended_stability")
    return result


def show_table(result):
    from IPython.display import display
    table = result.copy()
    table["variant"] = table.variant.map(VARIANTS)
    table["task"] = table.task.map(TASKS)
    table["both_converged"] = table.first_converged & table.repeat_converged
    table = table[["variant", "task", "train_rows", "validation_rows", "stability_ari",
                   "both_converged", "semantic_ok"]].rename(columns={
        "variant": "Вариант", "task": "Задача", "train_rows": "Обучение, окон",
        "validation_rows": "Валидация, окон", "stability_ari": "ARI двух запусков",
        "both_converged": "Оба запуска сошлись", "semantic_ok": "Смысл исходных групп установлен",
    })
    display(table.style.format({"ARI двух запусков": "{:.3f}"}))
    notes = result.loc[result.warnings.str.len().gt(0), ["variant", "task", "warnings"]].copy()
    if not notes.empty:
        notes["variant"] = notes.variant.map(VARIANTS)
        notes["task"] = notes.task.map(TASKS)
        display(notes.rename(columns={"variant": "Вариант", "task": "Задача", "warnings": "Замечания"}))


def plot_common_stability(result):
    import matplotlib.pyplot as plt
    variants = ["price_news_control", "extended_news_control", "extended_news"]
    names = ["Только цены", "+ дополнительные признаки", "+ дополнительные признаки и новости"]
    colors = ["#7DD3FC", "#2563EB", "#8B5CF6"]
    common = result.loc[result.variant.isin(variants)]
    minimum = float(common.stability_ari.min())
    left = min(0.0, minimum - 0.05)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained", sharex=True)
    for kind, ax in zip(TASKS, axes):
        data = common.loc[common.task.eq(kind)].set_index("variant").reindex(variants)
        values = data.stability_ari.to_numpy(dtype=float)
        ax.barh(np.arange(3), values, color=colors)
        for i, value in enumerate(values):
            if np.isfinite(value):
                ax.annotate(f"{value:.3f}", (value, i), xytext=(5, 0),
                            textcoords="offset points", va="center")
        ax.set(yticks=np.arange(3), yticklabels=names, xlabel="ARI двух запусков",
               xlim=(left, 1.16), title=TASKS[kind])
        ax.invert_yaxis()
        ax.axvline(0, color="#94A3B8", linewidth=.7)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Устойчивость к случайному старту на одинаковых валидационных окнах 2023 года")
    return fig
