#!/usr/bin/env bash
# Установка окружения проекта. Кроссплатформенно: macOS/Linux и Windows
# (через Git Bash — https://git-scm.com/downloads).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
REQUIREMENTS="$SCRIPT_DIR/requirements.txt"

# Определяем путь к python внутри venv в зависимости от ОС.
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
        ;;
    *)
        VENV_PYTHON="$VENV_DIR/bin/python"
        ;;
esac

SYSTEM_PYTHON=""
for candidate in python3.12 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
        candidate_path="$(command -v "$candidate")"
        if "$candidate_path" -c \
            'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' \
            >/dev/null 2>&1; then
            SYSTEM_PYTHON="$candidate_path"
            break
        fi
    fi
done

if [[ -z "$SYSTEM_PYTHON" ]]; then
    echo "Не найден Python версии 3.12 или новее." >&2
    echo "pip устанавливает библиотеки, но не сам Python." >&2
    echo "Установите Python 3.12+ с https://www.python.org/downloads/" >&2
    echo "и затем снова выполните ./setup.sh" >&2
    exit 1
fi

echo "Используется Python: $SYSTEM_PYTHON"
"$SYSTEM_PYTHON" --version

VENV_IS_COMPATIBLE=false
if [[ -x "$VENV_PYTHON" ]]; then
    if "$VENV_PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' \
        >/dev/null 2>&1; then
        VENV_IS_COMPATIBLE=true
    fi
fi

if [[ "$VENV_IS_COMPATIBLE" == false ]]; then
    if [[ -e "$VENV_DIR" ]]; then
        BACKUP_DIR="$SCRIPT_DIR/.venv.backup-$(date +%Y%m%d-%H%M%S)"
        echo "Существующая .venv несовместима. Перемещаю её в: $BACKUP_DIR"
        mv "$VENV_DIR" "$BACKUP_DIR"
    fi

    echo "Создаю локальное виртуальное окружение..."
    "$SYSTEM_PYTHON" -m venv "$VENV_DIR"
else
    echo "Совместимое окружение Python уже существует."
fi

echo "Обновляю pip..."
"$VENV_PYTHON" -m pip install --upgrade pip

echo "Устанавливаю библиотеки загрузчика через pip..."
"$VENV_PYTHON" -m pip install -r "$REQUIREMENTS"

echo "Проверяю окружение..."
"$VENV_PYTHON" - <<'PY'
import sys
from importlib.metadata import version

import pandas
import dotenv
import moexalgo
import tqdm
import duckdb

print(f"Python: {sys.version.split()[0]}")
print(f"pandas: {pandas.__version__}")
print(f"duckdb: {duckdb.__version__}")
print(f"moexalgo: {version('moexalgo')}")
PY

chmod +x "$SCRIPT_DIR/run_download.sh" 2>/dev/null || true

echo
echo "Настройка завершена. Запуск загрузки:"
echo "  $SCRIPT_DIR/run_download.sh"
