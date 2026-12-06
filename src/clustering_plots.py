"""Компактные таблицы, реальные примеры групп и графики результатов ML."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_data import literal
from clustering import RETURNS, LABELS, _predict
from statistical import TREND_COLORS, VOL_COLORS


TASK_NAMES = {"trend": "Тренды", "vol": "Волатильность"}
ALGORITHM_NAMES = {"minibatch": "MiniBatchKMeans", "gmm_diag": "GaussianMixture (diag)"}
VARIANT_NAMES = {"base":"Цены: основной",
                 "extended_full":"Цены + доп. признаки без новостей: 2024–2026",
                 "price_news_control":"Цены: общие окна 2024",
                 "extended_news_control":"Цены + доп. признаки без новостей: общие окна 2024",
                 "extended_news":"Цены + доп. признаки с новостями: общие окна 2024"}


def algorithm_table(table):
    result=table[["task","algorithm","silhouette","stability_ari","fit_seconds"]].copy()
    result["task"]=result.task.map(TASK_NAMES)
    result["algorithm"]=result.algorithm.map(ALGORITHM_NAMES)
    return result.rename(columns=dict(task="Задача",algorithm="Алгоритм",
        silhouette="Силуэт",stability_ari="ARI",fit_seconds="Обучение, с"))


def profile_table(selected, kind=None):
    frames=[]
    for task,artifact in selected.items():
        if kind is not None and task!=kind:
            continue
        frame=artifact["profile"].copy()
        frame["task"]=TASK_NAMES[task]
        frame["state"]=frame.cluster.map(artifact["mapping"]).map(LABELS[task]).fillna("Не интерпретирована")
        frame["median_return"]*=100
        frame["median_volatility"]*=100
        frames.append(frame)
    columns=["cluster","state","share_pct"]
    if kind=="trend":
        columns += ["median_direction","median_return"]
    elif kind=="vol":
        columns += ["median_volatility"]
    else:
        columns = ["task"]+columns+["median_direction","median_return","median_volatility"]
    return pd.concat(frames,ignore_index=True)[columns].rename(columns=dict(task="Задача",cluster="Группа",
        state="Состояние",share_pct="Доля окон, %",
        median_direction="Медиана D",median_return="Медиана изменения за окно, %",
        median_volatility="Медиана V, %"))


def group_text(artifact):
    kind=artifact["kind"]
    if not artifact["mapping"]:
        return "**Вывод по группам.** "+artifact["metrics"]["semantic_note"]
    inverse={state:group for group,state in artifact["mapping"].items()}
    profile=artifact["profile"].set_index("cluster")
    parts=[]
    for state,label in LABELS[kind].items():
        row=profile.loc[inverse[state]]
        value=f"{row.median_direction:.3f}" if kind=="trend" else f"{row.median_volatility*100:.3f}%"
        parts.append(f"{label.lower()} — {value}")
    if kind=="trend":
        return ("**Вывод по группам.** Обучающие группы различаются направлением движения. "
                "Медианы D: "+"; ".join(parts)+". Названия основаны на обучающих профилях; "
                "приведённые траектории показывают отдельные реальные примеры внутри групп.")
    return ("**Вывод по группам.** Медианы двухчасовой волатильности последовательно возрастают: "
            +"; ".join(parts)+". Уровни ML определяются группами, а не расчётными границами 0,3% и 0,7%.")


def selection_text(selected):
    paragraphs=[]
    for kind,artifact in selected.items():
        m=artifact["metrics"]
        state="Смысловые состояния установлены по обучающим профилям." if artifact["mapping"] else (
            "Смысловые состояния не установлены: сохраняются номера групп, но вывод о трёх рыночных состояниях пока невозможен.")
        paragraphs.append(f"**{TASK_NAMES[kind]}.** Выбран {ALGORITHM_NAMES[artifact['algorithm']]}. "
            f"Обучение: {m['fit_seconds']:.2f} с; устойчивость ARI: {m['stability_ari']:.3f}; "
            f"минимальная группа на настройке: {m['min_cluster_pct']:.1f}%. {state}")
    return "\n\n".join(paragraphs)


def size_control_table(table):
    frame=table[["task","sample","train_rows","min_cluster_pct",
                 "stability_ari","cross_size_ari","fit_seconds"]].copy()
    frame["task"]=frame.task.map(TASK_NAMES)
    return frame.rename(columns=dict(task="Задача",sample="Выборка",train_rows="Окон",
        min_cluster_pct="Меньшая группа, %",stability_ari="ARI повтора",
        cross_size_ari="ARI объёмов",fit_seconds="Обучение, с"))


def size_control_text(table, larger=None):
    parts=[]
    for kind in ["trend","vol"]:
        data=table.loc[table.task.eq(kind)]
        small=data.loc[data['sample'].eq('Исходная')].iloc[0]
        large=data.loc[data['sample'].eq('Увеличенная')].iloc[0]
        meaning="сохранён" if large.semantic_ok else "не подтверждён"
        text=(f"**{TASK_NAMES[kind]}.** Обучение: {int(small.train_rows):,} → {int(large.train_rows):,} окон; "
            f"ARI между разбиениями на одной настроечной выборке — {large.cross_size_ari:.3f}. "
            f"Смысл состояний при увеличении {meaning}. Время подгонки: "
            f"{small.fit_seconds:.2f} → {large.fit_seconds:.2f} с.")
        if larger and larger[kind]["mapping"]:
            artifact=larger[kind]
            inverse={state:group for group,state in artifact["mapping"].items()}
            profile=artifact["profile"].set_index("cluster")
            column="median_direction" if kind=="trend" else "median_volatility"
            values=[]
            for state,label in LABELS[kind].items():
                value=profile.loc[inverse[state],column]
                number=f"{value:.3f}" if kind=="trend" else f"{value*100:.3f}%"
                values.append(f"{label.lower()} — {number}")
            text+=(" Медианы D: " if kind=="trend" else " Медианы V: ")+"; ".join(values)+"."
        parts.append(text)
    return "\n\n".join(parts)


def plot_pilot(table):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,3.5),layout="constrained")
    names=[f"{TASK_NAMES[r.task]} · {ALGORITHM_NAMES[r.algorithm]}" for r in table.itertuples()]
    colors=["#8B5CF6" if x=="trend" else "#2563EB" for x in table.task]
    ax.barh(names,table.seconds,color=colors)
    for i,value in enumerate(table.seconds):ax.text(value,i,f" {value:.2f} с",va="center")
    ax.invert_yaxis()
    ax.set(xlabel="Время обучения, с",title="Пробный замер на ограниченной обучающей выборке")
    ax.margins(x=.15)
    return fig


def plot_group_examples(train, artifact):
    import matplotlib.pyplot as plt
    kind=artifact["kind"]
    colors=TREND_COLORS if kind=="trend" else VOL_COLORS
    labels=_predict(artifact["model"],artifact["transform"].transform(train))
    fig,axes=plt.subplots(1,3,figsize=(13,3.5),layout="constrained",sharex=True,sharey=True)
    for group,ax in enumerate(axes):
        members=train.loc[labels==group].sort_values(["window_end","ticker"])
        state=artifact["mapping"].get(group)
        color=colors.get(state,"#8B5CF6")
        if not members.empty:
            indices=np.unique(np.linspace(0,len(members)-1,5)[1:-1].astype(int))
            for i in indices:
                row=members.iloc[i]
                path=np.r_[100.,100*np.cumprod(1+row[RETURNS].to_numpy(dtype=float))]
                ax.plot(np.arange(25)*5,path,color=color,alpha=.65,linewidth=1.4,
                        label=f"{row.ticker} · {row.window_end:%d.%m.%Y %H:%M}")
            ax.legend(fontsize=6.5,loc="best",frameon=False)
        ax.axhline(100,color="#94A3B8",linewidth=.7,linestyle=":")
        name=LABELS[kind].get(state,"Смысл не установлен")
        ax.set(title=f"Группа {group}: {name}",xlabel="Минуты от начала окна")
    axes[0].set_ylabel("Цена в начале окна = 100")
    fig.suptitle(f"{TASK_NAMES[kind]}: реальные обучающие окна из каждой группы")
    return fig


def load_example(con, price_files, manifests, statistical_dir, state_meta, ticker, start, stop):
    from pathlib import Path
    con.read_parquet(price_files,hive_partitioning=False).create_view("ml_example_price",replace=True)
    con.read_parquet([str(Path(statistical_dir)/p) for p in state_meta["files"]],hive_partitioning=False).create_view("ml_example_stat",replace=True)
    for kind in ["trend","vol"]:
        if not manifests[kind]["files"]:
            raise ValueError("Нет проверочных оценок для подробного примера.")
        con.read_parquet(manifests[kind]["files"],hive_partitioning=False).create_view(f"ml_example_{kind}",replace=True)
    return con.sql(f"""SELECT p.window_end,p.pr_close,s.trend_state AS calculated_trend,
        s.vol_state AS calculated_vol,t.ml_state AS ml_trend,v.ml_state AS ml_vol
        FROM ml_example_price p LEFT JOIN ml_example_stat s USING(ticker,window_end)
        LEFT JOIN ml_example_trend t USING(ticker,window_end)
        LEFT JOIN ml_example_vol v USING(ticker,window_end)
        WHERE p.ticker={literal(ticker)} AND p.window_end>=TIMESTAMP {literal(start)}
            AND p.window_end<TIMESTAMP {literal(stop)} ORDER BY p.window_end""").df()


def plot_example(frame, kind, ticker):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch
    if frame.empty:raise ValueError("Для выбранного примера нет наблюдений.")
    data=frame.set_index("window_end")
    index=pd.date_range(data.index.min(),data.index.max(),freq="5min")
    data=data.reindex(index)
    colors=TREND_COLORS if kind=="trend" else VOL_COLORS
    fig,axes=plt.subplots(3,1,figsize=(12,5),sharex=True,layout="constrained",
                          gridspec_kw={"height_ratios":[3,.6,.6]})
    axes[0].plot(index,data.pr_close,color="#334155",linewidth=1.2)
    period=f"{index[0]:%d.%m.%Y}"
    if index[0].date()!=index[-1].date():
        period+=f"–{index[-1]:%d.%m.%Y}"
    axes[0].set(ylabel="Цена закрытия, руб.",title=f"{ticker}, {period}: {TASK_NAMES[kind].lower()}, расчётный подход и ML")
    for ax,column,name in zip(axes[1:],[f"calculated_{kind}",f"ml_{kind}"],["Расчётный","ML"]):
        for state in LABELS[kind]:
            mask=data[column].eq(state).fillna(False).to_numpy(dtype=bool)
            ax.scatter(index[mask],np.zeros(mask.sum()),c=colors[state],marker="s",s=25,linewidths=0)
        ax.set(yticks=[0],yticklabels=[name],ylim=(-.6,.6))
        ax.grid(False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M" if index[0].date()==index[-1].date() else "%d.%m %H:%M"))
    axes[-1].set_xlabel("Момент окончания двухчасового окна")
    handles=[Patch(facecolor=colors[s],label=text) for s,text in LABELS[kind].items()]
    fig.legend(handles=handles,loc="outside lower center",ncol=3,frameon=False)
    return fig


def example_text(frame, kind):
    parts=[]
    for column,name in [(f"calculated_{kind}","Расчётный подход"),(f"ml_{kind}","ML")]:
        values=frame[column].dropna()
        if values.empty:
            parts.append(f"{name}: смысловых оценок на выбранном участке нет.")
            continue
        counts=values.value_counts()
        leaders=counts[counts.eq(counts.max())].index.tolist()
        label=", ".join(LABELS[kind][s].lower() for s in leaders)
        fraction=100*counts.max()/len(values)
        first=pd.to_datetime(frame.loc[frame[column].notna(),"window_end"]).min()
        parts.append(f"{name}: чаще встречается {label} ({fraction:.1f}% доступных оценок); "
                     f"первая оценка — {first:%d.%m.%Y %H:%M}.")
    return "**Результат примера.** "+" ".join(parts)


def plot_quarter_dots(frame, kind):
    import matplotlib.pyplot as plt
    if frame.empty:
        fig,ax=plt.subplots(figsize=(9,2.5),layout="constrained")
        ax.text(.5,.5,"Смысловые состояния не установлены: квартальные доли не строятся.",ha="center",va="center")
        ax.set_axis_off();return fig
    periods=sorted(pd.to_datetime(frame.period.unique()))
    colors=TREND_COLORS if kind=="trend" else VOL_COLORS
    fig,axes=plt.subplots(1,3,figsize=(12,max(3.5,len(periods)*.35+1.5)),sharey=True,layout="constrained")
    for ax,(state,label) in zip(axes,LABELS[kind].items()):
        data=frame.loc[frame.ml_state.eq(state)].set_index("period").reindex(periods)
        y=np.arange(len(periods))
        ax.hlines(y,0,data.pct,color=colors[state],alpha=.3,linewidth=2)
        ax.scatter(data.pct,y,color=colors[state],s=40,zorder=3)
        for pos,value in zip(y,data.pct):
            if pd.notna(value):ax.text(min(value+2,96),pos,f"{value:.1f}",fontsize=8,va="center")
        ax.set(xlim=(0,105),xticks=[0,25,50,75,100],title=label,xlabel="Средняя доля, %")
        ax.grid(axis="x",alpha=.2);ax.grid(axis="y",visible=False)
    axes[0].set(yticks=np.arange(len(periods)),yticklabels=pd.PeriodIndex(periods,freq="Q").astype(str))
    axes[0].invert_yaxis()
    fig.suptitle(f"{TASK_NAMES[kind]}: квартальные доли ML на проверочном периоде")
    return fig


def plot_quarter_lines(frame, kind="trend"):
    import matplotlib.pyplot as plt
    if frame.empty:
        return plot_quarter_dots(frame, kind)
    periods = pd.date_range(pd.to_datetime(frame.period).min(),
                            pd.to_datetime(frame.period).max(), freq="QS")
    colors = TREND_COLORS if kind == "trend" else VOL_COLORS
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    for state, label in LABELS[kind].items():
        values = frame.loc[frame.ml_state.eq(state)].set_index("period").pct
        values.index = pd.to_datetime(values.index)
        # Отсутствующие кварталы оставляем разрывами.
        ax.plot(np.arange(len(periods)), values.reindex(periods), marker="o",
                color=colors[state], label=label, linewidth=2)
    ax.set(xticks=np.arange(len(periods)),
           xticklabels=pd.PeriodIndex(periods, freq="Q").astype(str),
           ylabel="Средняя доля, %", ylim=(0, 100),
           title=f"{TASK_NAMES[kind]}: квартальные доли ML на проверочном периоде")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.25), ncol=3, frameon=False)
    return fig


def plot_quarter_heatmap(frame, kind="vol"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    if frame.empty:
        return plot_quarter_dots(frame, kind)
    periods = pd.date_range(pd.to_datetime(frame.period).min(),
                            pd.to_datetime(frame.period).max(), freq="QS")
    data = frame.copy()
    data["period"] = pd.to_datetime(data.period)
    matrix = data.pivot(index="ml_state", columns="period", values="pct")
    matrix = matrix.reindex(index=list(LABELS[kind]), columns=periods)
    cmap = LinearSegmentedColormap.from_list("ml_shares", ["#F1F9FF", "#7DD3FC", "#2563EB", "#8B5CF6"])
    cmap.set_bad("#E5E7EB")
    fig, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
    values = matrix.to_numpy(dtype=float)
    picture = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, vmin=0, vmax=100)
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        ax.text(col, row, f"{value:.1f}%" if np.isfinite(value) else "—",
                ha="center", va="center", fontsize=9,
                color="white" if value >= 55 else "#1E293B")
    ax.set(xticks=np.arange(len(periods)),
           xticklabels=pd.PeriodIndex(periods, freq="Q").astype(str),
           yticks=np.arange(len(matrix)), yticklabels=list(LABELS[kind].values()),
           title=f"{TASK_NAMES[kind]}: квартальные доли ML на проверочном периоде")
    ax.tick_params(axis="x", rotation=45)
    fig.colorbar(picture, ax=ax, label="Средняя доля, %")
    return fig


def quarter_table(frame):
    if frame.empty:return pd.DataFrame({"Результат":["Нет интерпретированных состояний."]})
    result=frame.pivot(index="period",columns="ml_state",values="pct")
    all_labels={**LABELS["trend"],**LABELS["vol"]}
    result=result.rename(columns=all_labels)
    counts=frame.groupby("period").agg(Акций=("n_tickers","max"),Окон=("n_windows","max"))
    return result.join(counts).reset_index().rename(columns={"period":"Начало квартала"})


def quarter_text(frame, kind):
    if frame.empty:return "**Вывод.** Квартальные смысловые доли недоступны: интерпретация групп не установлена."
    parts=[]
    for state,label in LABELS[kind].items():
        values=frame.loc[frame.ml_state.eq(state),"pct"]
        parts.append(f"{label.lower()} — {values.min():.1f}–{values.max():.1f}%")
    result="**Результат.** Диапазоны средних квартальных долей: "+"; ".join(parts)+". "
    if kind=="vol":
        high=frame.loc[frame.ml_state.eq("high")].sort_values(["pct","period"],ascending=[False,True]).iloc[0]
        result+=f"Наибольшая доля высокого уровня — {high.pct:.1f}% в {pd.Period(high.period,freq='Q')}."
    else:
        pivot=frame.pivot(index="period",columns="ml_state",values="pct")
        balance=pivot["up"]-pivot["down"]
        period=balance.abs().idxmax()
        value=balance.loc[period]
        if value!=0:
            direction="восходящих" if value>0 else "нисходящих"
            result+=f"Наибольший перевес {direction} состояний — {abs(value):.1f} п.п. в {pd.Period(period,freq='Q')}."
        else:
            result+="Доли восходящих и нисходящих состояний равны во всех показанных кварталах."
    return result


def extended_text(table):
    if table.empty:return "**Расширенный блок не выполнялся.**"
    valid=int(table.semantic_ok.sum())
    rows=[f"**Результат расширения.** Смысл трёх состояний подтверждён у {valid} из {len(table)} моделей."]
    for kind in ["trend","vol"]:
        group=table.loc[table.task.eq(kind)]
        failed=group.loc[~group.semantic_ok,"variant"].tolist()
        if failed:
            rows.append(f"{TASK_NAMES[kind]}: интерпретация не подтверждена в вариантах "+", ".join(VARIANT_NAMES.get(x,x) for x in failed)+".")
        else:
            rows.append(f"{TASK_NAMES[kind]}: интерпретация сохраняется во всех расширенных и контрольных вариантах.")
    rows.append("Изменение групп при добавлении источников само по себе не означает улучшения. "
                "Гипотезы проверяются по базовым ценовым моделям; новостные контроли сопоставимы между собой на общих ключах.")
    return " ".join(rows)


def final_text(selected, coverage, config):
    parts=[]
    for kind,artifact in selected.items():
        n=artifact["metrics"]["train_rows"]
        meaning="состояния интерпретированы" if artifact["mapping"] else "смысл состояний не установлен"
        parts.append(f"**{TASK_NAMES[kind]}.** {ALGORITHM_NAMES[artifact['algorithm']]}, "
                     f"{n:,} обучающих окон; {meaning}.")
    for row in coverage.itertuples():
        fraction=100*row.states_available/row.observed if row.observed else 0.
        parts.append(f"**Применение: {TASK_NAMES[row.task].lower()}.** На периоде "
                     f"{row.first:%d.%m.%Y}–{row.last:%d.%m.%Y} доступны "
                     f"{row.states_available:,} смысловых оценок из {row.observed:,} наблюдаемых моментов "
                     f"({fraction:.1f}%), {row.tickers} акций.")
    parts.append("**Для следующего этапа.** Состояния и их доступность сохранены по ключу окна. "
                 "Сравнение с расчётным подходом и проверка двух гипотез выполняются в третьем ноутбуке "
                 "на общих доступных окнах проверочного периода.")
    return "\n\n".join(parts)


def plot_extended_comparison(extended, metric):
    """Сравнение только вариантов, построенных на одинаковых окнах."""
    import matplotlib.pyplot as plt
    variants = ["price_news_control", "extended_news_control", "extended_news"]
    names = ["Только цены", "+ дополнительные признаки", "+ дополнительные признаки и новости"]
    colors = ["#7DD3FC", "#2563EB", "#8B5CF6"]
    titles = {"silhouette": ("Силуэт", "Разделённость групп на общих окнах"),
              "min_cluster_pct": ("Доля меньшей группы, %", "Размер самой маленькой группы на настройке")}
    xlabel, title = titles[metric]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained", sharex=True)
    for kind, ax in zip(["trend", "vol"], axes):
        data = extended.loc[extended.task.eq(kind)].set_index("variant").reindex(variants)
        values = data[metric].to_numpy(dtype=float)
        ax.barh(np.arange(3), values, color=colors)
        for i, value in enumerate(values):
            if not np.isfinite(value):
                continue
            text = f"{value:.3f}" if metric == "silhouette" else f"{value:.2f}%"
            ax.annotate(text, (value, i), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=10)
        ax.set(yticks=np.arange(3), yticklabels=names, xlabel=xlabel, title=TASK_NAMES[kind])
        ax.invert_yaxis()
        ax.axvline(0, color="#94A3B8", linewidth=.7)
        ax.margins(x=.25)
        ax.grid(axis="y", visible=False)
    fig.suptitle(title)
    return fig


def extended_table(base, extended):
    rows=[]
    for kind,a in base.items():
        row=dict(a["metrics"]);row["comparison"]="основной ценовой вариант"
        row["variant"]="base"
        row["test_start"]=a["config"]["validation_stop"]
        row["test_stop"]=a["config"]["test_stop"]
        rows.append(row)
    data=pd.concat([pd.DataFrame(rows),extended],ignore_index=True)
    data["variant"]=data.variant.map(VARIANT_NAMES)
    data["test_period"]=data.test_start+" — "+data.test_stop+" (не вкл.)"
    columns=["variant","task","test_period","train_rows","silhouette",
             "min_cluster_pct","fit_seconds","semantic_ok"]
    result=data[columns].copy()
    result["task"]=result.task.map(TASK_NAMES)
    return result.rename(columns=dict(variant="Вариант",task="Задача",comparison="Сопоставимость",
        algorithm="Алгоритм",train_rows="Обучение, окон",validation_rows="Настройка, окон",
        silhouette="Силуэт",min_cluster_pct="Меньшая группа, %",fit_seconds="Обучение, с",
        semantic_ok="Смысл групп установлен",test_period="Проверочный период"))
