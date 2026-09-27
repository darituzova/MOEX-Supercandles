#!/usr/bin/env bash
# Кроссплатформенная обёртка запуска загрузчика SuperCandles.
# Работает на macOS/Linux (bash/zsh) и на Windows через Git Bash.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# На Windows venv кладёт интерпретатор в .venv/Scripts/python.exe,
# на macOS/Linux — в .venv/bin/python.
if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
elif [[ -x "$SCRIPT_DIR/.venv/Scripts/python.exe" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/Scripts/python.exe"
else
    echo "Python-окружение проекта не найдено." >&2
    echo "Сначала выполните:" >&2
    echo "  $SCRIPT_DIR/setup.sh" >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c 'import pandas, dotenv, moexalgo, tqdm, duckdb' >/dev/null 2>&1; then
    echo "В окружении отсутствуют библиотеки загрузчика." >&2
    echo "Выполните:" >&2
    echo "  $SCRIPT_DIR/setup.sh" >&2
    exit 1
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/download_supercandles.py" "$@"
