#!/usr/bin/env bash
# Запуск загрузчика SuperCandles из корня проекта.
# Windows: Git Bash; Linux/macOS: Bash.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOADER="$SCRIPT_DIR/downloads/download_supercandles.py"

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
elif [[ -x "$SCRIPT_DIR/.venv/Scripts/python.exe" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/Scripts/python.exe"
else
    echo "Окружение проекта не найдено. Выполните: bash setup.sh" >&2
    exit 1
fi

if [[ ! -f "$LOADER" ]]; then
    echo "Не найден загрузчик: $LOADER" >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c 'import pandas, dotenv, moexalgo, tqdm, duckdb' >/dev/null 2>&1; then
    echo "Не установлены библиотеки загрузчика. Выполните: bash setup.sh" >&2
    exit 1
fi

# Относительные пути в аргументах считаются от корня проекта.
cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" "$LOADER" "$@"
