"""Формальные правила, средние векторы GMM и содержательное сравнение k=2/k=3."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

import clustering as ml

TASKS = {"trend": "Тренды", "vol": "Волатильность"}


def rules_table():
    return pd.DataFrame([
        {"Задача": "Тренды", "Название": "Нисходящий", "Правило": "Медиана D < −0,1 и медианное изменение цены < 0"},
        {"Задача": "Тренды", "Название": "Нет выраженного тренда", "Правило": "|Медиана D| ≤ 0,1; средняя по D группа после упорядочения"},
        {"Задача": "Тренды", "Название": "Восходящий", "Правило": "Медиана D > 0,1 и медианное изменение цены > 0"},
        {"Задача": "Волатильность", "Название": "Низкая / средняя / высокая", "Правило": "Упорядочение трёх групп по медиане V"},
        {"Задача": "Волатильность", "Название": "Различимость уровней", "Правило": "Соседние медианы строго возрастают и следующая ≥ 1,15 × max(предыдущая, 10⁻⁸); разница > 10⁻⁸"},
        {"Задача": "Волатильность", "Название": "Разделение крайних групп", "Правило": "Q75(V низкой группы) ≤ Q25(V высокой группы)"},
        {"Задача": "Обе", "Название": "Совместное условие", "Правило": "Все три группы заполнены; все условия задачи выполнены одновременно, иначе названия не назначаются"},
    ])


def decoded_centers(artifact):
    transform = artifact["transform"]
    raw = np.asarray(artifact["model"].means_, dtype=float)
    if transform.extra or raw.shape != (3, 24):
        raise ValueError("Таблица центров рассчитана на основные ценовые GMM: 3 × 24")
    if artifact["kind"] == "trend" and transform.representation != "cumulative_path_l2_v1":
        raise ValueError("Ожидается нормированная накопленная траектория для трендов")
    # В основных моделях transform = (price - mean) / scale, без весов дополнительных блоков.
    return raw * float(transform.scale) + float(transform.mean)


def group_conditions(profile, kind):
    field = "median_direction" if kind == "trend" else "median_volatility"
    ordered = profile.sort_values(field).reset_index(drop=True)
    result = {}
    for rank, row in enumerate(ordered.itertuples(index=False)):
        present = bool(np.isfinite(row.n) and row.n > 0)
        if kind == "trend":
            if rank == 0:
                condition, passed = "Медиана D < −0,1; медиана изменения < 0", row.median_direction < -.1 and row.median_return < 0
            elif rank == 1:
                condition, passed = "|Медиана D| ≤ 0,1", abs(row.median_direction) <= .1
            else:
                condition, passed = "Медиана D > 0,1; медиана изменения > 0", row.median_direction > .1 and row.median_return > 0
        elif rank == 0:
            condition, passed = "Наименьшая медиана V", present
        else:
            previous = float(ordered.iloc[rank-1].median_volatility)
            condition = "Медиана V больше предыдущей > 10⁻⁸ и ≥ 1,15 × max(предыдущая, 10⁻⁸)"
            passed = row.median_volatility - previous > 1e-8 and row.median_volatility >= 1.15*max(previous, 1e-8)
        result[int(row.cluster)] = (condition, bool(present and passed))
    return result


def build_interpretation(selected, train, config, run_dir):
    verification, raw_rows, decoded_rows, center_tables, centers = [], [], [], {}, {}
    folder = Path(run_dir) / "cluster_interpretation"
    with redirect_stdout(StringIO()):
        for kind, artifact in selected.items():
            labels = ml._predict(artifact["model"], artifact["transform"].transform(train), config.threads)
            profile = ml.profiles(train, labels, kind)
            expected, passed, _ = ml.interpret(profile, kind)
            conditions = group_conditions(profile, kind)
            mapping = artifact["mapping"]
            for row in profile.itertuples(index=False):
                group = int(row.cluster)
                verification.append({
                    "Задача": TASKS[kind], "Группа": group, "Окон": row.n,
                    "Медиана D": row.median_direction, "Медиана изменения цены, %": 100*row.median_return,
                    "Медиана V, %": 100*row.median_volatility,
                    "Q25 V, %": 100*row.q25_volatility, "Q75 V, %": 100*row.q75_volatility,
                    "Условие группы": conditions[group][0], "Условие группы выполнено": conditions[group][1],
                    "Все условия задачи выполнены": bool(passed),
                    "Название по правилам": ml.LABELS[kind].get(expected.get(group), "Не назначено"),
                    "Сохранённое название": ml.LABELS[kind].get(mapping.get(group), "Не назначено"),
                    "Названия совпадают": expected.get(group) == mapping.get(group),
                })
            decoded = decoded_centers(artifact)
            centers[kind] = decoded
            table = pd.DataFrame({"Минута окна": np.arange(5, 121, 5)})
            for group in range(3):
                label = ml.LABELS[kind].get(mapping.get(group), "Не интерпретирована")
                table[f"Группа {group}: {label}"] = decoded[group] * (100 if kind == "vol" else 1)
                for j, feature in enumerate(artifact["transform"].model_input_names):
                    common = dict(task=kind, cluster=group, state=mapping.get(group), feature=feature,
                                  minute=5*(j+1))
                    raw_rows.append(dict(**common, center=float(artifact["model"].means_[group, j])))
                    decoded_rows.append(dict(**common, center=float(decoded[group, j])))
            center_tables[kind] = table
            ml.save_table(table, folder, f"centers_{kind}_readable")
        rules = rules_table()
        verification = pd.DataFrame(verification)
        ml.save_table(rules, folder, "interpretation_rules")
        ml.save_table(verification, folder, "interpretation_verification")
        ml.save_table(pd.DataFrame(raw_rows), folder, "centers_standardized")
        ml.save_table(pd.DataFrame(decoded_rows), folder, "centers_inverse_scaled")
    return dict(rules=rules, verification=verification, center_tables=center_tables,
                centers=centers, mappings={kind: a["mapping"] for kind, a in selected.items()})


def show_interpretation(result):
    from IPython.display import display
    print("Проверка правил на обучающих группах")
    table = result["verification"]
    display(table.style.format({c: "{:.3f}" for c in table if c.startswith(("Медиана", "Q25", "Q75"))}, na_rep="—"))
    for kind, table in result["center_tables"].items():
        print(TASKS[kind] + (": центры нормированного пути" if kind == "trend" else ": центры модулей изменений, %"))
        display(table.style.format({c: "{:.5f}" for c in table if c != "Минута окна"}))


def plot_centers(result, kind):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for group, values in enumerate(result["centers"][kind]):
        state = result["mappings"][kind].get(group)
        label = f"Группа {group}: {ml.LABELS[kind].get(state, 'Без названия')}"
        minutes = np.arange(5, 121, 5)
        if kind == "trend":
            minutes, values = np.r_[0, minutes], np.r_[0, values]
        else:
            values = values * 100
        ax.plot(minutes, values, marker=".", linewidth=1.6, label=label)
    ax.set(xlabel="Минута двухчасового окна", title=TASKS[kind] + ": средние векторы компонентов GMM",
           ylabel="Нормированный ценовой путь" if kind == "trend" else "Модуль пятиминутного изменения, %")
    ax.axhline(0, color="#94A3B8", linewidth=.7)
    ax.legend(fontsize=8)
    return fig


def compare_two_three(train, validation, selected, candidates, config, state_meta, run_dir):
    rows, transitions, transitions_pct = [], {}, {}
    threshold = float(state_meta["trend_threshold"])
    for kind, artifact in selected.items():
        x_train = artifact["transform"].transform(train)
        x_validation = artifact["transform"].transform(validation)
        labels = {}
        for k, model in [(2, candidates[kind, 2]), (3, artifact["model"])]:
            groups = ml._predict(model, x_train, config.threads)
            labels[k] = ml._predict(model, x_validation, config.threads)
            for group in range(k):
                mask = groups == group
                d, v = train.direction.to_numpy()[mask], train.volatility.to_numpy()[mask]
                n = int(mask.sum())
                rows.append({"Задача": TASKS[kind], "k": k, "Группа": group,
                             "Название при k=3": ml.LABELS[kind].get(artifact["mapping"].get(group), "Не назначено") if k == 3 else "Не назначаем",
                             "Окон": n, "Доля, %": 100*n/len(train),
                             "Медиана D": float(np.median(d)) if n else np.nan,
                             "Медиана V, %": float(100*np.median(v)) if n else np.nan,
                             "Расчётный спад, %": float(100*np.mean(d <= -threshold)) if n else np.nan,
                             "Расчётный нейтральный, %": float(100*np.mean(np.abs(d) < threshold)) if n else np.nan,
                             "Расчётный рост, %": float(100*np.mean(d >= threshold)) if n else np.nan})
        matrix = np.bincount(labels[2]*3+labels[3], minlength=6).reshape(2, 3)
        columns = [f"k=3, {g}: {ml.LABELS[kind].get(artifact['mapping'].get(g), 'Без названия')}" for g in range(3)]
        counts = pd.DataFrame(matrix, columns=columns, index=["k=2, группа 0", "k=2, группа 1"])
        counts.index.name = "Группа при k=2"
        totals = counts.sum(axis=1)
        percentages = counts.div(totals.where(totals.gt(0)), axis=0)*100
        transitions[kind], transitions_pct[kind] = counts, percentages
    profiles = pd.DataFrame(rows)
    with redirect_stdout(StringIO()):
        folder = Path(run_dir) / "k2_k3_interpretation"
        ml.save_table(profiles, folder, "training_profiles")
        for kind in TASKS:
            ml.save_table(transitions[kind].reset_index(), folder, f"validation_overlap_{kind}")
            ml.save_table(transitions_pct[kind].reset_index(), folder, f"validation_overlap_{kind}_row_pct")
    return profiles, transitions, transitions_pct


def show_two_three_profiles(profiles):
    from IPython.display import display
    print("Содержательные профили k=2 и k=3: обучение, без изменения названий")
    display(profiles.style.format({c: "{:.3f}" for c in profiles if c.endswith("%") or c == "Медиана D"}, na_rep="—"))


def show_two_three_overlap(transitions, percentages):
    from IPython.display import display
    for kind in TASKS:
        print(TASKS[kind] + ": распределение одних валидационных окон, количество")
        display(transitions[kind])
        print(TASKS[kind] + ": проценты внутри строки k=2")
        display(percentages[kind].style.format("{:.2f}", na_rep="—"))


def show_two_three(profiles, transitions, percentages):
    """Совместный вывод сохранён для совместимости; ноутбук вызывает части раздельно."""
    show_two_three_profiles(profiles)
    show_two_three_overlap(transitions, percentages)
