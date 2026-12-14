#!/usr/bin/env bash
set -euo pipefail

[[ $# -eq 2 ]] || { echo "用法: $0 <源虚拟环境> <目标程序目录>" >&2; exit 2; }
source_python="$(realpath "$1")/bin/python"
target="$(realpath "$2")"
wheels="${NOUS_RUNTIME_WHEEL_DIR:-${NOUS_COMFY_WHEEL_DIR:-}}"
[[ -x "$source_python" && "$source_python" != "$target/.venv/bin/python" ]] || exit 2

mkdir -p "$target/.nous-wheels"
uv pip freeze --python "$source_python" | python3 -c '
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

wheel_dir, target = sys.argv[1:]
for raw in sys.stdin:
    line = raw.rstrip("\n")
    if line.startswith("-e "):
        raise SystemExit("存在 editable 依赖，请先提供对应版本的 wheel")
    name, separator, url = line.partition(" @ ")
    if not separator or not url.startswith("file:"):
        print(line)
        continue
    source = Path(unquote(urlsplit(url).path))
    if not source.is_file() and wheel_dir:
        source = Path(wheel_dir) / source.name
    if source.suffix != ".whl" or not source.is_file():
        raise SystemExit(f"缺少 {name} 的本地 wheel：{source.name}")
    destination = Path(target) / source.name
    shutil.copy2(source, destination)
    print(f"{name} @ {destination.as_uri()}")
' "$wheels" "$target/.nous-wheels" > "$target/.nous-requirements.txt"

version="$("$source_python" -IB -c 'import platform; print(platform.python_version())')"
cd "$target"
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python "$version" .venv
elif [[ "$(.venv/bin/python -IB -c 'import platform; print(platform.python_version())')" != "$version" ]]; then
  echo "目标虚拟环境的 Python 版本与源环境不一致" >&2
  exit 2
fi
uv pip install --python .venv/bin/python --no-deps -r .nous-requirements.txt
