"""Ограниченное обучение кластеризации и порционное применение к окнам MOEX."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import date
import hashlib
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd

from analysis_data import literal, timed, write_json

RETURNS = [f"r{i:02d}" for i in range(24)]
TRADE = ["trade_turnover", "trade_count", "trade_imbalance", "trade_empty"]
ORDER = ["order_put", "order_cancel", "order_imbalance", "order_cancel_share", "order_empty"]
MACRO = ["rvi_close", "rvi_age", "usd", "eur", "cny", "key_rate"]
NEWS = ["news_all", "news_company"]
LABELS = {"trend": {"up": "Восходящий", "down": "Нисходящий", "flat": "Нет выраженного тренда"},
          "vol": {"low": "Низкая", "medium": "Средняя", "high": "Высокая"}}
ALGORITHMS = ("minibatch", "gmm_diag")
CODE_VERSION = "ml_2026_11_29_v1"


@dataclass(frozen=True)
class MLConfig:
    train_start: str = "2020-01-01"
    train_stop: str = "2023-01-01"
    validation_stop: str = "2024-01-01"
    test_stop: str = "2026-10-01"
    news_test_stop: str = "2024-12-17"
    train_limit: int = 40000
    validation_limit: int = 12000
    pilot_limit: int = 6000
    extended_limit: int = 12000
    silhouette_limit: int = 1200
    batch_rows: int = 30000
    seed: int = 42
    threads: int = 2
    max_iter: int = 60

    def validate(self):
        dates = [date.fromisoformat(x) for x in
                 [self.train_start, self.train_stop, self.validation_stop, self.test_stop]]
        if not all(a < b for a, b in zip(dates, dates[1:])):
            raise ValueError("Периоды обучения, настройки и проверки должны следовать друг за другом.")
        if min(self.train_limit, self.validation_limit, self.pilot_limit, self.extended_limit) < 30:
            raise ValueError("Для трёх групп нужен содержательный объём выборки (не менее 30 окон).")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _file_stamp(path):
    path = Path(path)
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def _relation(con, path, view):
    con.read_parquet(str(path), hive_partitioning=False).create_view(view, replace=True)


def save_table(frame, run_dir, name):
    folder = Path(run_dir) / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    with timed("Запись сводки ML", run_dir, table=name):
        frame.to_parquet(folder / f"{name}.parquet", index=False)
        frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")


def initialize(project_dir, statistical_dir, run_dir, config):
    """Не меняем первый запуск; связываем ML с его манифестами и параметрами."""
    config.validate()
    root, statistical_dir, run_dir = map(Path, [project_dir, statistical_dir, run_dir])
    window_meta = json.loads((statistical_dir / "windows_meta.json").read_text(encoding="utf-8"))
    state_meta = json.loads((statistical_dir / "states_meta.json").read_text(encoding="utf-8"))
    if (window_meta["config"]["minutes"], window_meta["config"]["step_minutes"]) != (120, 5):
        raise ValueError("Ожидаются окна 120 минут с шагом 5 минут из первого ноутбука.")
    if not (window_meta["config"]["start"] <= config.train_start
            and window_meta["config"]["stop"] >= config.test_stop):
        raise ValueError("Сохранённые окна не охватывают заданные периоды ML.")
    for name in window_meta["files"]:
        if not (statistical_dir / name).is_file():
            raise FileNotFoundError(statistical_dir / name)
    for name in state_meta["files"]:
        if not (statistical_dir / name).is_file():
            raise FileNotFoundError(statistical_dir / name)
    source_meta=root/"data_clean/meta/tradestats_meta.json"
    if source_meta.exists() and window_meta.get("source_prepared_at"):
        current=json.loads(source_meta.read_text(encoding="utf-8")).get("prepared_at")
        if current and current!=window_meta["source_prepared_at"]:
            raise ValueError("Версия TRADESTATS отличается от версии сохранённых окон первого ноутбука.")
    signature = _digest(dict(code=CODE_VERSION, config=asdict(config),
                             windows=_file_stamp(statistical_dir / "windows_meta.json"),
                             states=_file_stamp(statistical_dir / "states_meta.json")))
    manifest = run_dir / "ml_config.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["signature"] != signature:
        raise ValueError("Этот RUN_ID содержит другие параметры. Задайте новый RUN_ID ML.")
    run_dir.mkdir(parents=True, exist_ok=True)
    import sklearn
    import duckdb
    import joblib
    write_json(manifest, dict(signature=signature, config=asdict(config),
               source_statistical_run=str(statistical_dir.resolve()),
               window_config=window_meta["config"], statistical_states=state_meta,
               code=CODE_VERSION, sklearn=sklearn.__version__, duckdb=duckdb.__version__,
               joblib=joblib.__version__, split="train / validation / test; full windows within period"))
    return window_meta, state_meta


def _copy(con, query, target, run_dir, stage):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial.parquet")
    with timed(stage, run_dir, partition=target.stem):
        con.execute(f"COPY ({query}) TO {literal(temporary.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)")
        temporary.replace(target)


def _cached(target, inputs):
    stamp = target.with_suffix(".inputs.json")
    signature = _digest(dict(code=CODE_VERSION, files=[_file_stamp(p) for p in inputs]))
    if target.exists() and stamp.exists():
        if json.loads(stamp.read_text(encoding="utf-8"))["signature"] == signature:
            return True, signature
    return False, signature


def prepare_price_features(con, project_dir, statistical_dir, run_dir, window_meta):
    """Правила пригодности берём из готовых окон; создаём только последовательности."""
    root, statistical_dir, run_dir = map(Path, [project_dir, statistical_dir, run_dir])
    files = []
    for item in window_meta["files"]:
        window_file = statistical_dir / item
        month = window_file.stem.removeprefix("windows_")
        year, number = map(int, month.split("-"))
        paths = sorted((root / f"data_clean/data/dataset=tradestats/year={year}/month={number}").glob("*.parquet"))
        # В некоторых подготовках месяц записан с ведущим нулём.
        if not paths:
            paths = sorted((root / f"data_clean/data/dataset=tradestats/year={year}/month={number:02d}").glob("*.parquet"))
        if not paths:
            raise FileNotFoundError(f"Нет TRADESTATS за {month}.")
        target = run_dir / "features" / "price" / f"features_{month}.parquet"
        cached, signature = _cached(target, [window_file, *paths])
        if not cached:
            with timed("Регистрация ленивой ценовой проекции", run_dir, partition=month, scope="query_setup"):
                con.read_parquet([str(p) for p in paths], hive_partitioning=False).project(
                    "ticker, tradedate, tradetime, pr_close").create_view("ml_month_prices", replace=True)
                _relation(con, window_file, "ml_month_windows")
            # Все лаги внутри даты; завершённое окно проверено общей функцией ноутбука 1.
            lags = ", ".join(f"lag(ret, {23-i}) OVER z AS {name}" for i, name in enumerate(RETURNS))
            query = f"""WITH p AS (
                SELECT ticker, tradedate, tradedate + tradetime AS moment, pr_close,
                    lag(pr_close) OVER (PARTITION BY ticker, tradedate ORDER BY tradetime) AS prev
                FROM ml_month_prices), r AS (
                SELECT *, (pr_close-prev)/nullif(prev,0) AS ret FROM p), x AS (
                SELECT ticker, moment, {lags} FROM r
                WINDOW z AS (PARTITION BY ticker, tradedate ORDER BY moment))
                SELECT w.*, {', '.join('CASE WHEN w.eligible THEN x.'+c+' END AS '+c for c in RETURNS)}
                FROM ml_month_windows w LEFT JOIN x ON w.ticker=x.ticker AND w.window_end=x.moment"""
            _copy(con, query, target, run_dir, "Чтение цен, лаги и запись признаков")
            write_json(target.with_suffix(".inputs.json"), dict(signature=signature))
        files.append(str(target))
    write_json(run_dir / "price_features_meta.json", dict(files=files, features=RETURNS,
               order="oldest return first", key=["ticker", "window_end"],
               eligibility_source=str(statistical_dir / "windows_meta.json")))
    return files


def open_features(con, files, view="ml_features"):
    con.read_parquet([str(p) for p in files], hive_partitioning=False).create_view(view, replace=True)


def period_condition(start, stop):
    # Внутридневные окна не пересекают полуночные границы периодов; условие фиксируем явно.
    return (f"window_start >= TIMESTAMP {literal(start)} "
            f"AND window_end < TIMESTAMP {literal(stop)}")


def sample_windows(con, start, stop, limit, view="ml_features", news=False):
    eligible = "feature_eligible" if view == "ml_extended" else "eligible"
    predicate = f"{eligible} AND {period_condition(start, stop)}"
    if news:
        predicate += " AND news_all IS NOT NULL AND news_company IS NOT NULL"
    groups = con.sql(f"SELECT count(DISTINCT (ticker,date_trunc('quarter',window_end))) FROM {view} WHERE {predicate}").fetchone()[0]
    if not groups:
        raise ValueError(f"Нет пригодных окон на периоде [{start}, {stop}).")
    quota = max(1, limit // groups)
    # Равномерный отбор во времени внутри акции и квартала; итог снова хронологический.
    query = f"""WITH ranked AS (
        SELECT *, row_number() OVER z - 1 AS rn, count(*) OVER z_all AS nn
        FROM {view} WHERE {predicate}
        WINDOW z AS (PARTITION BY ticker,date_trunc('quarter',window_end) ORDER BY window_end),
               z_all AS (PARTITION BY ticker,date_trunc('quarter',window_end)))
        SELECT * EXCLUDE(rn,nn) FROM ranked
        WHERE rn % CAST(ceil(nn*1.0/{quota}) AS BIGINT) =
              CAST(floor(ceil(nn*1.0/{quota})/2) AS BIGINT)
        ORDER BY window_end,ticker LIMIT {int(limit)}"""
    return con.sql(query).df()


def load_samples(con, run_dir, config, view="ml_features", news=False, limit=None):
    with timed("Чтение ограниченных обучающей и настроечной выборок", run_dir):
        train = sample_windows(con, config.train_start, config.train_stop,
                               limit or config.train_limit, view, news)
        validation = sample_windows(con, config.train_stop, config.validation_stop,
                                    config.validation_limit, view, news)
    save_table(pd.DataFrame([
        dict(period=name, rows=len(frame), tickers=frame.ticker.nunique(),
             first=frame.window_end.min(), last=frame.window_end.max())
        for name, frame in [("Обучение", train), ("Выбор алгоритма", validation)]]), run_dir,
        f"sample_coverage_{view}_{'news' if news else 'all'}")
    return train, validation


class FeatureTransform:
    """Для трендов — форма накопленного пути, для волатильности — модули изменений."""
    def __init__(self, kind, extra=False, news=False):
        self.kind, self.extra, self.news = kind, extra, news
        self.trend_mode = "cumulative_path_l2_v1"
        self.blocks = [TRADE, ORDER, MACRO] + ([NEWS] if news else []) if extra else []
        self.columns = RETURNS + [c for b in self.blocks for c in b]

    @property
    def representation(self):
        if self.kind == "vol":
            return "absolute_returns_global_scale_v1"
        return getattr(self, "trend_mode", "signed_returns_global_scale_v1")

    @property
    def model_input_names(self):
        if self.kind == "trend" and self.representation == "cumulative_path_l2_v1":
            price = [f"path_{minute:03d}" for minute in range(5, 121, 5)]
        else:
            price = RETURNS
        return price + [c for block in self.blocks for c in block]

    def fit(self, frame):
        from sklearn.preprocessing import StandardScaler
        price = self._price(frame)
        self.mean = float(price.mean())
        self.scale = max(float(price.std()), 1e-8)
        self.scalers = [StandardScaler().fit(frame[b].to_numpy(dtype=float)) for b in self.blocks]
        return self

    def _price(self, frame):
        price = frame[RETURNS].to_numpy(dtype=np.float64)
        if self.kind == "vol":
            return np.abs(price)
        # Старые сохранённые преобразования продолжают работать со старым входом.
        if self.representation != "cumulative_path_l2_v1":
            return price
        # P_j/P_0 - 1: вся траектория, не готовый D и не расчётный класс.
        path = np.cumprod(1 + price, axis=1) - 1
        increments = np.diff(np.column_stack([np.zeros(len(path)), path]), axis=1)
        scale = np.linalg.norm(increments, axis=1, keepdims=True)
        # Постоянная цена остаётся нулевой траекторией; направление знаками не меняем.
        return np.divide(path, scale, out=np.zeros_like(path), where=scale > 0)

    def transform(self, frame):
        price = (self._price(frame)-self.mean)/self.scale
        if not self.extra:
            return np.ascontiguousarray(price, dtype=np.float64)
        parts = [price/np.sqrt(24)]
        parts.extend(sc.transform(frame[b].to_numpy(dtype=float))/np.sqrt(len(b))
                     for b, sc in zip(self.blocks, self.scalers))
        return np.ascontiguousarray(np.column_stack(parts), dtype=np.float64)


def estimator(algorithm, config, seed):
    if algorithm == "minibatch":
        from sklearn.cluster import MiniBatchKMeans
        return MiniBatchKMeans(n_clusters=3, batch_size=1024, max_iter=config.max_iter,
               n_init=3, max_no_improvement=8, random_state=seed)
    if algorithm == "gmm_diag":
        from sklearn.mixture import GaussianMixture
        return GaussianMixture(n_components=3, covariance_type="diag", max_iter=config.max_iter,
               n_init=1, tol=1e-3, reg_covar=1e-4, random_state=seed)
    raise ValueError(algorithm)


def _fit(model, matrix, config):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=config.threads):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(matrix)
    return model, [str(w.message) for w in caught]


def _predict(model, matrix, threads=2):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=threads):
        return model.predict(matrix)


def profiles(frame, clusters, kind):
    data = frame[["direction", "volatility"]].copy()
    data["window_return"] = np.prod(1+frame[RETURNS].to_numpy(dtype=float), axis=1)-1
    data["cluster"] = clusters
    result = data.groupby("cluster").agg(n=("direction", "size"),
        median_direction=("direction", "median"), median_return=("window_return", "median"),
        median_volatility=("volatility", "median"),
        q25_volatility=("volatility",lambda x:x.quantile(.25)),
        q75_volatility=("volatility",lambda x:x.quantile(.75))).reindex(range(3))
    result["share_pct"] = 100*result.n/len(frame)
    return result.reset_index()


def interpret(profile, kind):
    if profile.n.isna().any():
        return {}, False, "Не все три группы заполнены на обучении."
    if kind == "vol":
        order = profile.sort_values("median_volatility").cluster.astype(int).tolist()
        values = profile.set_index("cluster").loc[order, "median_volatility"].to_numpy()
        p=profile.set_index("cluster")
        ok = bool(np.all(np.diff(values) > 1e-8)
                  and np.all(values[1:] >= 1.15*np.maximum(values[:-1],1e-8))
                  and p.loc[order[0],"q75_volatility"] <= p.loc[order[2],"q25_volatility"])
        note="Медианы V различаются, крайние группы разделены по межквартильным диапазонам." if ok else (
            "Медианы или диапазоны V недостаточно разделены; названия уровней автоматически не присвоены.")
        return dict(zip(order, ["low", "medium", "high"])) if ok else {}, ok, note
    order = profile.sort_values("median_direction").cluster.astype(int).tolist()
    p = profile.set_index("cluster")
    down, flat, up = order
    # Это диагностика смысла групп, не порог расчётного классификатора ±0,3.
    ok = bool(p.loc[down,"median_direction"] < -.1 and p.loc[up,"median_direction"] > .1
              and abs(p.loc[flat,"median_direction"]) <= .1
              and p.loc[down,"median_return"] < 0 < p.loc[up,"median_return"])
    text = "Знаки и медианы направленности согласуются с тремя состояниями." if ok else (
        "Три кластера не дают убедительных направлений. Нужен просмотр профилей; смысловые метки не назначены.")
    return dict(zip(order, ["down", "flat", "up"])) if ok else {}, ok, text


def _bounded_silhouette(matrix, labels, limit):
    from sklearn.metrics import silhouette_score
    idx = np.unique(np.linspace(0, len(matrix)-1, min(limit, len(matrix))).astype(int))
    selected = labels[idx]
    if not 1 < len(np.unique(selected)) < len(idx):
        return np.nan
    return float(silhouette_score(matrix[idx], selected))


def pilot(train, config, run_dir):
    """Малый замер не используется как выбор алгоритма или оценка качества."""
    import joblib
    target = Path(run_dir)/"pilot.joblib"
    fingerprint = _digest(dict(config=asdict(config),trend_representation=FeatureTransform("trend").representation,
        data=hashlib.sha256(pd.util.hash_pandas_object(train[["ticker","window_end",*RETURNS]],index=False).values.tobytes()).hexdigest()))
    if target.exists():
        cached = joblib.load(target)
        if cached["fingerprint"] == fingerprint:
            return cached["table"]
    indices = np.unique(np.linspace(0,len(train)-1,min(config.pilot_limit,len(train))).astype(int))
    small = train.iloc[indices]
    rows = []
    for kind in ["trend", "vol"]:
        transform = FeatureTransform(kind).fit(small)
        x = transform.transform(small)
        for algorithm in ALGORITHMS:
            with timed("Пробное обучение", run_dir, kind=kind, algorithm=algorithm):
                started = perf_counter()
                model, notes = _fit(estimator(algorithm, config, config.seed), x, config)
                seconds = perf_counter()-started
            rows.append(dict(task=kind, algorithm=algorithm, rows=len(small),
                             features=x.shape[1], seconds=seconds, warnings="; ".join(notes)))
    table = pd.DataFrame(rows)
    joblib.dump(dict(fingerprint=fingerprint, table=table), target)
    save_table(table,run_dir,"pilot")
    return table


def suggested_train_limit(pilot_table, config, seconds_target=20.):
    """Ориентир по малому замеру; время не обязано расти строго линейно."""
    rates=pilot_table.seconds/np.maximum(pilot_table.rows,1)
    limit=int(seconds_target/max(float(rates.max()),1e-6))
    return min(config.train_limit,max(1000,limit))


def train_candidate(train, validation, kind, algorithm, config, run_dir,
                    name="base", extra=False, news=False, repeat=True):
    import joblib
    from sklearn.metrics import adjusted_rand_score
    directory = Path(run_dir)/"models"/name
    directory.mkdir(parents=True, exist_ok=True)
    target = directory/f"{kind}_{algorithm}.joblib"
    representation_signature = {"trend_representation": FeatureTransform(kind).representation} if kind == "trend" else {}
    signature = _digest(dict(code=CODE_VERSION,interpretation_version=2,config=asdict(config),kind=kind,algorithm=algorithm,
        **representation_signature,
        extra=extra,news=news,repeat=repeat,
        train=train[["ticker","window_end"]].astype(str).values.tolist(),
        validation=validation[["ticker","window_end"]].astype(str).values.tolist(),
        values=hashlib.sha256(pd.util.hash_pandas_object(
            pd.concat([train,validation],ignore_index=True)[FeatureTransform(kind,extra,news).columns+["direction","volatility"]],
            index=False).values.tobytes()).hexdigest()))
    if target.exists():
        cached = joblib.load(target)
        if cached["signature"] == signature:
            return cached
        # Сохраняем предыдущий вариант для последующего сравнения представлений.
        import shutil
        history = directory / "history" / f"{target.stem}_{cached['signature'][:16]}.joblib"
        history.parent.mkdir(exist_ok=True)
        if not history.exists():
            shutil.copy2(target, history)
    transform = FeatureTransform(kind,extra,news)
    with timed("Преобразование ограниченных матриц", run_dir, model=f"{name}/{kind}/{algorithm}"):
        transform.fit(train)
        x, val = transform.transform(train), transform.transform(validation)
    with timed("Обучение модели", run_dir, model=f"{name}/{kind}/{algorithm}"):
        started = perf_counter()
        model, notes = _fit(estimator(algorithm, config, config.seed), x, config)
        fit_seconds = perf_counter()-started
    with timed("Применение на обучении и настройке", run_dir, model=f"{name}/{kind}/{algorithm}"):
        labels = _predict(model,x,config.threads)
        validation_labels = _predict(model,val,config.threads)
    profile = profiles(train,labels,kind)
    mapping, semantic_ok, semantic_note = interpret(profile,kind)
    stability, repeat_seconds = np.nan, 0.
    if repeat:
        with timed("Повтор обучения для устойчивости групп", run_dir, model=f"{kind}/{algorithm}"):
            started = perf_counter()
            other, _ = _fit(estimator(algorithm,config,config.seed+1),x,config)
            repeat_seconds = perf_counter()-started
            stability = float(adjusted_rand_score(validation_labels,_predict(other,val,config.threads)))
    with timed("Внутренние характеристики на ограниченной выборке", run_dir):
        silhouette = _bounded_silhouette(val,validation_labels,config.silhouette_limit)
    counts = np.bincount(validation_labels,minlength=3)
    metrics = dict(variant=name,task=kind,algorithm=algorithm,train_rows=len(train),
        validation_rows=len(validation), min_cluster_pct=float(100*counts.min()/counts.sum()),
        cluster_sizes=" / ".join(map(str,counts)),silhouette=silhouette,stability_ari=stability,
        fit_seconds=fit_seconds,repeat_seconds=repeat_seconds,
        converged=bool(getattr(model,"converged_",getattr(model,"n_iter_",config.max_iter)<config.max_iter)),semantic_ok=semantic_ok,
        semantic_note=semantic_note,warnings="; ".join(notes))
    artifact = dict(signature=signature,model=model,transform=transform,kind=kind,
        algorithm=algorithm,mapping=mapping,profile=profile,metrics=metrics,
        config=asdict(config),feature_order=transform.columns,
        representation=transform.representation,model_input_names=transform.model_input_names,
        model_path=str(target.resolve()))
    joblib.dump(artifact,target)
    save_table(profile,run_dir,f"profile_{name}_{kind}_{algorithm}")
    return artifact


def compare_algorithms(train, validation, config, run_dir):
    artifacts = {(kind,algorithm):train_candidate(train,validation,kind,algorithm,config,run_dir)
                 for kind in ["trend","vol"] for algorithm in ALGORITHMS}
    table = pd.DataFrame([a["metrics"] for a in artifacts.values()])
    save_table(table,run_dir,"algorithm_comparison")
    return artifacts,table


def training_size_control(con, baseline, validation, config, run_dir, limit=100000):
    """Меняем только объём обучения; алгоритмы, настройка и критерии остаются прежними."""
    from sklearn.metrics import adjusted_rand_score
    if limit <= config.train_limit:
        raise ValueError("Контрольный лимит должен превышать исходный.")
    variant=f"size_{int(limit)}"
    with timed("Отбор увеличенной обучающей выборки",run_dir,limit=int(limit)):
        train=sample_windows(con,config.train_start,config.train_stop,int(limit))
    larger_config=replace(config,train_limit=int(limit))
    larger={}
    rows=[]
    for kind,small in baseline.items():
        large=train_candidate(train,validation,kind,small["algorithm"],larger_config,run_dir,
                              name=variant,repeat=True)
        larger[kind]=large
        with timed("Устойчивость при изменении объёма обучения",run_dir,task=kind):
            old_labels=_predict(small["model"],small["transform"].transform(validation),config.threads)
            new_labels=_predict(large["model"],large["transform"].transform(validation),config.threads)
            cross_ari=float(adjusted_rand_score(old_labels,new_labels))
        for size,artifact in [("Исходная",small),("Увеличенная",large)]:
            metrics=dict(artifact["metrics"])
            metrics.update(sample=size,cross_size_ari=cross_ari,
                compared_validation_rows=len(validation),
                validation_fingerprint=_digest(validation[["ticker","window_end"]].astype(str).values.tolist()))
            rows.append(metrics)
    table=pd.DataFrame(rows)
    save_table(table,run_dir,"training_size_control")
    return larger,table,train


def choose(artifacts, algorithm_overrides=None, label_overrides=None):
    """Не используем расчётные классы или тестовый период для выбора."""
    selected = {}
    for kind in ["trend","vol"]:
        candidates = [a for (task,_),a in artifacts.items() if task==kind]
        for index, candidate in enumerate(candidates):
            key = f"{kind}/{candidate['algorithm']}"
            override = (label_overrides or {}).get(key)
            if override is not None:
                if set(map(int,override)) != {0,1,2} or set(override.values()) != set(LABELS[kind]):
                    raise ValueError(f"Нужна однозначная интерпретация трёх групп: {key}.")
                candidate = copy_artifact(candidate)
                candidate["mapping"] = {int(k):v for k,v in override.items()}
                candidate["metrics"]["semantic_ok"] = True
                candidate["metrics"]["semantic_note"] = "Интерпретация подтверждена по обучающим профилям."
                candidates[index] = candidate
        override = (algorithm_overrides or {}).get(kind)
        if override:
            selected[kind] = next(a for a in candidates if a["algorithm"]==override)
        else:
            def score(a):
                m = a["metrics"]
                quality = .6*np.nan_to_num(m["silhouette"],nan=-1.)+.4*np.nan_to_num(m["stability_ari"],nan=0.)
                return (m["semantic_ok"],m["converged"] and m["min_cluster_pct"]>0,quality,-m["fit_seconds"])
            selected[kind] = max(candidates,key=score)
    return selected


def save_selection(selected, run_dir):
    import joblib
    folder=Path(run_dir)/"models/selected"
    folder.mkdir(parents=True,exist_ok=True)
    metadata={}
    for kind,artifact in selected.items():
        artifact["model_path"]=str((folder/f"{kind}.joblib").resolve())
        joblib.dump(artifact,artifact["model_path"])
        metadata[kind]=dict(algorithm=artifact["algorithm"],mapping=artifact["mapping"],
            model_path=artifact["model_path"],features=artifact["feature_order"],
            representation=artifact["transform"].representation,
            model_input_names=artifact["transform"].model_input_names,
            semantic_note=artifact["metrics"]["semantic_note"],
            training_rows=artifact["metrics"]["train_rows"],
            validation_rows=artifact["metrics"]["validation_rows"],model_config=artifact["config"],
            signature=artifact["signature"],interpretation_period="training only")
    write_json(Path(run_dir)/"selected_models.json",metadata)


def copy_artifact(artifact):
    result = dict(artifact)
    result["metrics"] = dict(artifact["metrics"])
    return result


def _assert_unique(con, view, keys):
    key = ",".join(keys)
    n = con.sql(f"SELECT count(*)-count(DISTINCT ({key})) FROM {view}").fetchone()[0]
    if n:
        raise ValueError(f"Неуникальный ключ {view}: {keys}.")


def _external_views(con, root):
    folder = Path(root)/"data_clean/sources"
    for file,view in [("rvi_daily.parquet","ml_rvi"),("exchange_rates.parquet","ml_fx"),
                      ("key_rate.parquet","ml_rate")]:
        _relation(con,folder/file,view)
    _assert_unique(con,"ml_rvi",["date"])
    _assert_unique(con,"ml_fx",["date","currency"])
    _assert_unique(con,"ml_rate",["date"])
    con.sql("""SELECT date, max(rate_rub) FILTER(WHERE currency='USD') AS usd,
        max(rate_rub) FILTER(WHERE currency='EUR') AS eur,
        max(rate_rub) FILTER(WHERE currency='CNY') AS cny
        FROM ml_fx GROUP BY date""").create_view("ml_fx_wide",replace=True)
    _relation(con,folder/"financial_news/news_prepared.parquet","ml_news")
    _relation(con,folder/"financial_news/news_company_links.parquet","ml_links")
    _assert_unique(con,"ml_news",["news_id"])
    _assert_unique(con,"ml_links",["news_id","ticker"])
    # Только агрегаты по дате; тексты и модельные оценки в матрицу не попадают.
    con.sql("SELECT date, count(*) AS n FROM ml_news GROUP BY date").create_view("ml_news_day",replace=True)
    con.sql("""SELECT n.date,l.ticker,count(*) AS n FROM ml_news n
        JOIN ml_links l USING(news_id) GROUP BY n.date,l.ticker""").create_view("ml_news_company",replace=True)


def prepare_extended_features(con, root, run_dir, price_files):
    """Узкие месячные соединения, без материализации исходных широких наборов."""
    root,run_dir = Path(root),Path(run_dir)
    source = root/"data_clean/sources"
    context_files = [source/p for p in ["rvi_daily.parquet","exchange_rates.parquet","key_rate.parquet",
                      "financial_news/news_prepared.parquet","financial_news/news_company_links.parquet"]]
    with timed("Дневной контекст и новостные агрегаты",run_dir):
        _external_views(con,root)
    files=[]
    for price_file in price_files:
        price_file=Path(price_file)
        month=price_file.stem.removeprefix("features_")
        year,number=map(int,month.split("-"))
        inputs={}
        for dataset in ["tradestats","orderstats"]:
            paths=sorted((root/f"data_clean/data/dataset={dataset}/year={year}/month={number}").glob("*.parquet"))
            if not paths:
                paths=sorted((root/f"data_clean/data/dataset={dataset}/year={year}/month={number:02d}").glob("*.parquet"))
            if not paths:
                raise FileNotFoundError(f"Нет {dataset} за {month}.")
            inputs[dataset]=paths
        target=run_dir/"features/extended"/price_file.name
        cached,signature=_cached(target,[price_file,*context_files,*inputs["tradestats"],*inputs["orderstats"]])
        if not cached:
            with timed("Регистрация ленивых проекций активности",run_dir,partition=month,scope="query_setup"):
                _relation(con,price_file,"ml_price_part")
                con.read_parquet([str(p) for p in inputs["tradestats"]],hive_partitioning=False).project(
                    "ticker,tradedate,tradetime,val,val_b,val_s,trades").create_view("ml_trade_part",replace=True)
                con.read_parquet([str(p) for p in inputs["orderstats"]],hive_partitioning=False).project(
                    "ticker,tradedate,tradetime,put_orders,put_orders_b,put_orders_s,cancel_orders"
                ).create_view("ml_order_part",replace=True)
            query="""WITH joined AS (
                SELECT t.*,t.tradedate+t.tradetime AS moment,o.put_orders,o.put_orders_b,
                    o.put_orders_s,o.cancel_orders
                FROM ml_trade_part t LEFT JOIN ml_order_part o USING(ticker,tradedate,tradetime)),
            rolling AS (
                SELECT ticker,moment,
                    count(val) OVER z AS nt,count(put_orders) OVER z AS no,
                    count(val_b) OVER z AS nb,count(val_s) OVER z AS ns,count(trades) OVER z AS nc,
                    count(put_orders_b) OVER z AS nob,count(put_orders_s) OVER z AS nos,
                    count(cancel_orders) OVER z AS noc,
                    sum(val) OVER z AS turnover,sum(trades) OVER z AS deals,
                    sum(val_b-val_s) OVER z AS imbalance,
                    sum(put_orders) OVER z AS puts,sum(cancel_orders) OVER z AS cancels,
                    sum(put_orders_b-put_orders_s) OVER z AS order_difference
                FROM joined WINDOW z AS (PARTITION BY ticker,tradedate ORDER BY moment
                    RANGE BETWEEN INTERVAL '115 minutes' PRECEDING AND CURRENT ROW)),
            activity AS (
                SELECT *,nt=24 AND nb=24 AND ns=24 AND nc=24 AND no=24 AND nob=24 AND nos=24 AND noc=24 AS activity_ok
                FROM rolling),
            context AS (
                SELECT f.*,a.activity_ok,
                    CASE WHEN a.activity_ok THEN ln(1+a.turnover) END AS trade_turnover,
                    CASE WHEN a.activity_ok THEN ln(1+a.deals) END AS trade_count,
                    CASE WHEN a.activity_ok THEN CASE WHEN a.turnover=0 THEN 0 ELSE a.imbalance/a.turnover END END AS trade_imbalance,
                    CASE WHEN a.activity_ok THEN CAST(a.turnover=0 AS DOUBLE) END AS trade_empty,
                    CASE WHEN a.activity_ok THEN ln(1+a.puts) END AS order_put,
                    CASE WHEN a.activity_ok THEN ln(1+a.cancels) END AS order_cancel,
                    CASE WHEN a.activity_ok THEN CASE WHEN a.puts=0 THEN 0 ELSE a.order_difference/a.puts END END AS order_imbalance,
                    CASE WHEN a.activity_ok THEN CASE WHEN a.puts+a.cancels=0 THEN 0 ELSE a.cancels/(a.puts+a.cancels) END END AS order_cancel_share,
                    CASE WHEN a.activity_ok THEN CAST(a.puts+a.cancels=0 AS DOUBLE) END AS order_empty,
                    r.rvi_close,date_diff('day',r.date,f.tradedate) AS rvi_age,
                    x.usd,x.eur,x.cny,k.key_rate,
                    CASE WHEN ng.n IS NOT NULL THEN ln(1+ng.n) END AS news_all,
                    CASE WHEN ng.n IS NOT NULL THEN ln(1+coalesce(nc.n,0)) END AS news_company
                FROM ml_price_part f LEFT JOIN activity a ON f.ticker=a.ticker AND f.window_end=a.moment
                ASOF LEFT JOIN ml_rvi r ON f.tradedate>r.date
                ASOF LEFT JOIN ml_fx_wide x ON f.tradedate>=x.date
                ASOF LEFT JOIN ml_rate k ON f.tradedate>=k.date
                LEFT JOIN ml_news_day ng ON ng.date=f.tradedate-INTERVAL '1 day'
                LEFT JOIN ml_news_company nc ON nc.date=f.tradedate-INTERVAL '1 day' AND nc.ticker=f.ticker)
            SELECT *,eligible AND coalesce(activity_ok,false) AND rvi_close IS NOT NULL
                AND rvi_age IS NOT NULL AND usd IS NOT NULL AND eur IS NOT NULL AND cny IS NOT NULL
                AND key_rate IS NOT NULL AS feature_eligible,
                CASE WHEN NOT eligible THEN quality_reason
                     WHEN NOT coalesce(activity_ok,false) THEN 'missing_trade_or_order_window'
                     WHEN rvi_close IS NULL OR usd IS NULL OR eur IS NULL OR cny IS NULL OR key_rate IS NULL
                     THEN 'missing_external_context' ELSE 'ok' END AS feature_reason
            FROM context"""
            _copy(con,query,target,run_dir,"Активность, временные соединения и запись")
            write_json(target.with_suffix(".inputs.json"),dict(signature=signature))
        files.append(str(target))
    write_json(run_dir/"extended_features_meta.json",dict(files=files,blocks=dict(price=RETURNS,trade=TRADE,order=ORDER,macro=MACRO,news=NEWS),
        temporal_rules=dict(rvi="last date strictly before window date",fx_rate="latest effective date <= window date",
                            news="previous calendar day, only dates with recorded corpus activity"),
        news_zero="zero company mentions only among recorded publications of an observed corpus day",
        missing="no future fill; incomplete source windows excluded; absent news days remain NULL"))
    return files


def predict_files(con, files, selected, config, run_dir, name="base", start=None, stop=None, news=False):
    """Все проверочные окна, включая причины недоступности; RAM ограничена batch_rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    run_dir=Path(run_dir)
    start,stop=start or config.validation_stop,stop or config.test_stop
    manifests={}
    for kind,artifact in selected.items():
        targets=[]
        for part in files:
            target=run_dir/"predictions"/name/kind/Path(part).name.replace("features_","states_")
            # Не создаём пустые месяцы вне проверочного периода.
            month=Path(part).stem.removeprefix("features_")
            if month < start[:7] or month > stop[:7]:
                continue
            signature=_digest(dict(source=_file_stamp(part),model=artifact["signature"],mapping=artifact["mapping"],start=start,stop=stop,news=news))
            marker=target.with_suffix(".prediction.json")
            if target.exists() and marker.exists() and json.loads(marker.read_text())["signature"]==signature:
                targets.append(str(target));continue
            _relation(con,part,"ml_predict_part")
            # Проецируем только нужные признаки; остальные расширенные поля не читаем.
            eligibility="feature_eligible" if artifact["transform"].extra else "eligible"
            reason="feature_reason" if artifact["transform"].extra else "quality_reason"
            columns=", ".join(artifact["feature_order"])
            query=f"""SELECT ticker,window_start,window_end,{eligibility} AS source_eligible,
                {reason} AS source_reason,{columns}
                FROM ml_predict_part WHERE {period_condition(start,stop)} ORDER BY window_end,ticker"""
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix(".partial.parquet")
            writer=None
            operation_times=dict(query_setup_seconds=0.,read_seconds=0.,transform_seconds=0.,
                                 predict_seconds=0.,write_seconds=0.)
            with timed("Чтение, применение и запись состояний ML",run_dir,model=f"{name}/{kind}",partition=month):
                started=perf_counter()
                relation=con.sql(query)
                operation_times["query_setup_seconds"]+=perf_counter()-started
                started=perf_counter()
                reader=relation.fetch_record_batch(config.batch_rows)
                operation_times["read_seconds"]+=perf_counter()-started
                try:
                    while True:
                        started=perf_counter()
                        try:
                            batch=next(reader)
                        except StopIteration:
                            break
                        frame=batch.to_pandas()
                        operation_times["read_seconds"]+=perf_counter()-started
                        values=frame[artifact["feature_order"]].to_numpy(dtype=float)
                        mask=frame.source_eligible.to_numpy(dtype=bool)&np.isfinite(values).all(axis=1)
                        result=frame[["ticker","window_start","window_end"]].copy()
                        result["cluster"]=pd.Series(pd.NA,index=frame.index,dtype="Int64")
                        result["ml_state"]=pd.Series(pd.NA,index=frame.index,dtype="string")
                        result["feature_eligible"]=mask
                        result["reason"]=frame.source_reason.astype("string")
                        result.loc[frame.source_eligible & ~mask,"reason"]="missing_or_nonfinite_feature"
                        if mask.any():
                            started=perf_counter()
                            matrix=artifact["transform"].transform(frame.loc[mask])
                            operation_times["transform_seconds"]+=perf_counter()-started
                            started=perf_counter()
                            clusters=_predict(artifact["model"],matrix,config.threads)
                            operation_times["predict_seconds"]+=perf_counter()-started
                            result.loc[mask,"cluster"]=clusters
                            result.loc[mask,"ml_state"]=pd.Series(clusters,index=frame.index[mask]).map(artifact["mapping"]).astype("string")
                            result.loc[mask,"reason"]="ok" if artifact["mapping"] else "cluster_semantics_unresolved"
                        result["state_available"]=result.ml_state.notna()
                        started=perf_counter()
                        table=pa.Table.from_pandas(result,preserve_index=False)
                        if writer is None:
                            writer=pq.ParquetWriter(temporary,table.schema,compression="zstd")
                        writer.write_table(table)
                        operation_times["write_seconds"]+=perf_counter()-started
                finally:
                    if writer is not None:
                        started=perf_counter()
                        writer.close()
                        operation_times["write_seconds"]+=perf_counter()-started
                if writer is not None:
                    temporary.replace(target)
                    with (run_dir/"application_timings.jsonl").open("a",encoding="utf-8") as stream:
                        stream.write(json.dumps(dict(model=f"{name}/{kind}",month=month,
                            recorded_at=pd.Timestamp.now(tz="UTC").isoformat(),**operation_times))+"\n")
            if writer is not None:
                write_json(marker,dict(signature=signature));targets.append(str(target))
        manifest=dict(task=kind,variant=name,files=targets,key=["ticker","window_end"],
            start=start,stop_exclusive=stop,algorithm=artifact["algorithm"],
            mapping=artifact["mapping"],semantic_ok=bool(artifact["mapping"]),
            model_path=artifact["model_path"],features=artifact["feature_order"],
            representation=artifact["transform"].representation,
            model_input_names=artifact["transform"].model_input_names,
            prediction_signature=artifact["signature"],config=asdict(config))
        manifest["model_config"]=artifact["config"]
        manifest["training_rows"]=artifact["metrics"]["train_rows"]
        write_json(run_dir/f"predictions_{name}_{kind}.json",manifest)
        manifests[kind]=manifest
    return manifests


def quarterly_shares(con, prediction_manifest, sectors_file):
    if not prediction_manifest["files"]:
        return pd.DataFrame()
    open_features(con,prediction_manifest["files"],"ml_predictions")
    _relation(con,sectors_file,"ml_sectors")
    _assert_unique(con,"ml_sectors",["ticker"])
    kind=prediction_manifest["task"]
    states=",".join("("+literal(c)+")" for c in LABELS[kind])
    query=f"""WITH total AS (
        SELECT ticker,date_trunc('quarter',window_end)::DATE AS period,count(*) AS n
        FROM ml_predictions WHERE state_available GROUP BY ticker,period),
    counts AS (
        SELECT ticker,date_trunc('quarter',window_end)::DATE AS period,ml_state,count(*) AS nn
        FROM ml_predictions WHERE state_available GROUP BY ticker,period,ml_state),
    stock_shares AS (
        SELECT t.ticker,t.period,s.ml_state,100.*coalesce(c.nn,0)/t.n AS pct,t.n
        FROM total t CROSS JOIN (VALUES {states}) s(ml_state)
        LEFT JOIN counts c USING(ticker,period,ml_state))
    SELECT period,ml_state,avg(pct) AS pct,count(*) AS n_tickers,sum(n) AS n_windows
    FROM stock_shares GROUP BY period,ml_state ORDER BY period,ml_state"""
    return con.sql(query).df()


def prediction_coverage(con, manifests):
    rows=[]
    for kind,manifest in manifests.items():
        if not manifest["files"]:continue
        open_features(con,manifest["files"],"ml_coverage")
        rows.append(con.sql(f"""SELECT {literal(kind)} AS task,count(*) AS observed,
            count(*) FILTER(WHERE feature_eligible) AS feature_eligible,
            count(*) FILTER(WHERE state_available) AS states_available,
            count(DISTINCT ticker) AS tickers,min(window_end) AS first,max(window_end) AS last
            FROM ml_coverage""").df())
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()


def expanded_experiments(con, root, files, selected_base, config, run_dir):
    """Без перебора алгоритмов: полный вариант и три контроля на общих новостных ключах."""
    import joblib
    open_features(con,files,"ml_extended")
    limit=config.extended_limit
    adaptive=Path(run_dir)/"effective_training_limit.json"
    if adaptive.exists():
        limit=min(limit,json.loads(adaptive.read_text(encoding="utf-8"))["effective_limit"])
    train,validation=load_samples(con,run_dir,config,"ml_extended",limit=limit)
    news_train,news_validation=load_samples(con,run_dir,config,"ml_extended",news=True,limit=limit)
    groups=[("extended_full",train,validation,True,False),
            ("price_news_control",news_train,news_validation,False,False),
            ("extended_news_control",news_train,news_validation,True,False),
            ("extended_news",news_train,news_validation,True,True)]
    rows=[]
    selected_models={}
    for name,tr,va,extra,news in groups:
        chosen={}
        for kind,base in selected_base.items():
            artifact=train_candidate(tr,va,kind,base["algorithm"],config,run_dir,
                                     name,extra,news,repeat=False)
            chosen[kind]=artifact
            row=dict(artifact["metrics"])
            row["comparison"]="полный период" if name=="extended_full" else "общие новостные ключи"
            row["test_start"]=config.validation_stop
            row["test_stop"]=config.test_stop if name=="extended_full" else min(config.test_stop,config.news_test_stop)
            rows.append(row)
        selected_models[name]=chosen
    # Для новостных контролей один набор тестовых ключей, включая одинаковые исключения.
    common_files=[]
    for part in files:
        if not config.validation_stop[:7] <= Path(part).stem.removeprefix("features_") <= config.news_test_stop[:7]:continue
        _relation(con,part,"ml_news_source")
        target=Path(run_dir)/"features/news_common"/Path(part).name
        cached,sig=_cached(target,[part])
        if not cached:
            _copy(con,"SELECT * FROM ml_news_source WHERE feature_eligible AND news_all IS NOT NULL AND news_company IS NOT NULL",
                  target,run_dir,"Сохранение общих ключей новостного эксперимента")
            write_json(target.with_suffix(".inputs.json"),dict(signature=sig))
        common_files.append(str(target))
    manifests={}
    for name,chosen in selected_models.items():
        restricted=name!="extended_full"
        manifests[name]=predict_files(con,common_files if restricted else files,chosen,config,run_dir,
                                     name,stop=min(config.test_stop,config.news_test_stop) if restricted else config.test_stop)
    table=pd.DataFrame(rows)
    save_table(table,run_dir,"extended_comparison")
    joblib.dump(selected_models,Path(run_dir)/"extended_selected.joblib")
    return table,manifests
