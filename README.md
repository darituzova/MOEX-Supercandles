# Загрузка данных MOEX AlgoPack SuperCandles

Загрузчик скачивает данные MOEX AlgoPack **SuperCandles** — три отдельных
набора 5-минутных метрик микроструктуры рынка (`tradestats`, `orderstats`,
`obstats`) — по акциям индекса IMOEX и сохраняет их локально в формате
**Parquet** с Hive-партиционированием, для последующего анализа в Jupyter
через **DuckDB**.

Это НЕ обычные свечи OHLCV. Подробнее о наборах — см. раздел
[«Что такое SuperCandles»](#что-такое-supercandles) ниже.

## Требования

- Windows 10/11 (скрипты кроссплатформенные и также работают на macOS/Linux);
- на Windows — [Git for Windows](https://git-scm.com/downloads) (даёт Git Bash,
  нужен для запуска `.sh`-скриптов);
- Python 3.12 или новее;
- API-ключ AlgoPack;
- доступ к интернету;
- свободное место на диске (Parquet с сжатием обычно в разы компактнее CSV,
  но для 46 тикеров × 3 набора × несколько лет истории закладывайте
  запас в десятки ГБ).

## Установка

1. Откройте **Git Bash** (или обычный терминал на macOS/Linux) в каталоге
   проекта.
2. Скопируйте `.env.example` в `.env` и впишите свой ключ:

   ```bash
   cp .env.example .env
   ```

   Файл `.env` должен выглядеть так:

   ```dotenv
   API_KEY=ваш_ключ_algopack
   ```

3. Запустите установку окружения:

   ```bash
   ./setup.sh
   ```

   Скрипт создаст локальное виртуальное окружение `.venv` и установит
   зависимости из `requirements.txt` через `pip`.

## Список акций (tickers.csv)

Файл `tickers.csv` — пример состава из 46 ликвидных акций индекса IMOEX,
формат:

```csv
ticker,start_date
SBER,
GAZP,2020-01-01
```

- Если `start_date` пустая — скрипт сам определит первую доступную дату
  истории SuperCandles для этого тикера (отдельно для каждого набора
  данных) бинарным поиском и не будет спрашивать её повторно при
  следующих запусках вручную — он просто переиспользует уже накопленные
  в `data/` данные при повторном запуске.
- **Важно:** состав индекса IMOEX периодически пересматривается MOEX
  (обычно раз в квартал). Список в `tickers.csv` актуален на момент
  подготовки проекта — перед началом сбора данных для курсовой сверьте
  его с текущей базой расчёта индекса на
  [странице MOEX](https://www.moex.com/ru/index/IMOEX/constituents) и
  поправьте при необходимости.

## Обычный запуск

Загрузка всех тикеров из `tickers.csv`, все три набора (`tradestats`,
`orderstats`, `obstats`), от автоматически определённой даты до сегодня:

```bash
./run_download.sh
```

Загрузка по конкретному диапазону дат:

```bash
./run_download.sh --end 2025-12-31
```

Загрузка одного или нескольких тикеров вручную, без `tickers.csv`:

```bash
./run_download.sh --ticker SBER,GAZP --start 2023-01-01 --end 2025-12-31
```

Загрузка только одного набора данных (например, только `tradestats`):

```bash
./run_download.sh --dataset tradestats
```

Полный список аргументов:

| Аргумент | Назначение | По умолчанию |
|---|---|---|
| `--ticker` | Тикер(ы) через запятую | из `tickers.csv` |
| `--start` | Начальная дата YYYY-MM-DD | автоопределение |
| `--end` | Конечная дата YYYY-MM-DD | сегодня |
| `--dataset` | `tradestats` / `orderstats` / `obstats` / `all` | `all` |
| `--data-dir` | Каталог Parquet-хранилища | `./data` |
| `--config` | Путь к `tickers.csv` | `./tickers.csv` |
| `--chunk-days` | Размер запроса в днях (лимит API — 1000 строк) | `3` |
| `--retries` | Число попыток на чанк | `3` |

При повторном запуске загрузка продолжается с последней сохранённой
записи по каждому тикеру и набору данных отдельно. Уже записанные строки
повторно не добавляются (проверяется по паре `tradedate`+`tradetime`).

## Запуск в tmux / фоновом режиме (длительная загрузка)

Если тикеров и лет истории много, загрузка может занять часы. На
macOS/Linux удобно использовать `tmux`:

```bash
tmux new -s moex
./run_download.sh 2>&1 | tee -a moex.log
```

Отсоединиться: `Ctrl+B`, затем `D`. Вернуться: `tmux attach -t moex`.

На Windows без `tmux` проще запустить загрузку в отдельном окне Git Bash
и не закрывать его, либо использовать `nohup`-аналоги вроде `start` в
PowerShell, либо просто оставить терминал открытым на время загрузки.

## Проверка результатов

Данные сохраняются в Hive-партиционированную структуру:

```text
data/
├── dataset=tradestats/year=2024/month=1/data_0.parquet
├── dataset=orderstats/year=2024/month=1/data_0.parquet
└── dataset=obstats/year=2024/month=1/data_0.parquet
```

Партиции — по (`dataset`, `year`, `month`); по дням не партиционируем,
чтобы не плодить множество мелких файлов.

## Что такое SuperCandles

SuperCandles — это агрегированные метрики микроструктуры рынка, которые
MOEX считает сама на основе трёх разных источников:

- **tradestats** — метрики потока сделок;
- **orderstats** — метрики потока заявок;
- **obstats** — метрики состояния стакана.

Все три — с фиксированным интервалом 5 минут, но с разными наборами
колонок (20–30 полей у каждого). Загрузчик хранит их раздельно —
объединение (JOIN) выполняется отдельно, на этапе анализа.

## Работа в Jupyter

### Запуск Jupyter Lab

```bash
cd путь/к/проекту
.venv/Scripts/activate   # Windows (Git Bash: source .venv/Scripts/activate)
# или source .venv/bin/activate  # macOS/Linux
pip install jupyterlab
jupyter lab
```

Откроется браузер с интерфейсом Jupyter Lab. Откройте (или создайте)
ноутбук в каталоге проекта — тогда относительные пути вида `data/...`
будут указывать прямо на скачанные данные.

### Чтение Parquet через DuckDB

```python
import duckdb

con = duckdb.connect()

# Один набор данных, все партиции:
df = con.execute("""
    SELECT *
    FROM read_parquet('data/dataset=tradestats/**/*.parquet', hive_partitioning=1)
    WHERE secid = 'SBER' AND tradedate BETWEEN '2024-01-01' AND '2024-01-31'
    ORDER BY tradedate, tradetime
""").df()

df.head()
```

### Мерж трёх наборов (пример SQL JOIN)

Три набора объединяются по ключу (`secid`, `tradedate`, `tradetime`):

```python
merged = con.execute("""
    SELECT
        t.secid, t.tradedate, t.tradetime,
        t.* EXCLUDE (secid, tradedate, tradetime, dataset, year, month),
        o.* EXCLUDE (secid, tradedate, tradetime, dataset, year, month),
        b.* EXCLUDE (secid, tradedate, tradetime, dataset, year, month)
    FROM read_parquet('data/dataset=tradestats/**/*.parquet', hive_partitioning=1) t
    JOIN read_parquet('data/dataset=orderstats/**/*.parquet', hive_partitioning=1) o
        USING (secid, tradedate, tradetime)
    JOIN read_parquet('data/dataset=obstats/**/*.parquet', hive_partitioning=1) b
        USING (secid, tradedate, tradetime)
    WHERE t.secid = 'SBER'
    ORDER BY t.tradedate, t.tradetime
""").df()
```

Замените `JOIN` на `LEFT JOIN`, если для части временных отметок один из
наборов может отсутствовать.

## Что делать при ошибках

- **`API_KEY не найден`** — проверьте, что файл `.env` лежит рядом со
  скриптом и содержит строку `API_KEY=...` без кавычек и пробелов вокруг
  `=`.
- **Ошибка по конкретному тикеру** — загрузчик не прерывает весь прогон
  из-за одного сбойного тикера: ошибка печатается в конце списком, а
  успешно скачанные тикеры и наборы данных остаются на диске. Повторный
  запуск `./run_download.sh` продолжит только то, что не докачалось.
- **`В окружении отсутствуют библиотеки загрузчика`** — выполните заново
  `./setup.sh`.
- **Медленное определение первой доступной даты** — если для тикера в
  `tickers.csv` вручную указать `start_date`, автопоиск (бинарный поиск
  по годам истории) для этого тикера не выполняется и загрузка
  начинается сразу с указанной даты.
- **Данные не читаются через `read_parquet` с фильтром `secid`** —
  убедитесь, что путь содержит `**` (рекурсивный поиск по всем
  партициям year/month) и передан параметр `hive_partitioning=1`.
