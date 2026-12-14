#!/usr/bin/env bash
set -euo pipefail

[[ $# -eq 1 ]] || { echo "用法: $0 <已验证的 ComfyUI 目录>" >&2; exit 2; }
[[ $EUID -ne 0 ]] || { echo "请用 ComfyUI 的服务用户运行" >&2; exit 2; }
src="$(realpath "$1")"
runtime_root="${NOUS_RUNTIME_ROOT:-/media/heygo/program/apps/nous-engine/runtimes}"
target="$(realpath -m "$runtime_root/comfyui")"
state="${NOUS_COMFY_STATE_ROOT:-/media/heygo/storage/nous/comfyui}"
models="${NOUS_COMFY_MODELS_ROOT:-/media/heygo/storage/models/nous/comfyui}"
wheels="${NOUS_COMFY_WHEEL_DIR:-}"

[[ -x "$src/.venv/bin/python" && -r "$src/main.py" && -r "$src/extra_model_paths.yaml" ]] ||
  { echo "源目录缺少 ComfyUI、Python 环境或模型路径配置" >&2; exit 2; }
[[ "$target/" != "$src/"* && "$src/" != "$target/"* ]] ||
  { echo "源目录与运行目录必须独立" >&2; exit 2; }
if [[ -e "$target" && ! -f "$target/.nous-preparing" ]]; then
  echo "目标运行目录已存在: $target" >&2
  exit 2
fi
mkdir -p "$target" "$state/input" "$state/user" "$models/models" "$models/weights"
touch "$target/.nous-preparing"
rsync -a --exclude=/.venv/ --exclude=/output/ --exclude=/temp/ --exclude=/input/ --exclude=/user/ \
  --exclude=/models/ --exclude=/weights/ --exclude=/.comfy-downloads/ "$src/" "$target/"
for dir in input user; do
  if [[ -d "$src/$dir" ]]; then
    rsync -a --ignore-existing "$src/$dir/" "$state/$dir/"
  fi
done
for dir in models weights; do
  if [[ -d "$src/$dir" ]]; then
    rsync -a --ignore-existing "$src/$dir/" "$models/$dir/"
  fi
  if [[ ! -L "$target/$dir" ]]; then
    ln -s "$models/$dir" "$target/$dir"
  fi
done

mkdir -p "$target/.nous-wheels"
uv pip freeze --python "$src/.venv/bin/python" | python3 -c '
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

version="$("$src/.venv/bin/python" -IB -c 'import platform; print(platform.python_version())')"
cd "$target"
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python "$version" .venv
elif [[ "$(.venv/bin/python -IB -c 'import platform; print(platform.python_version())')" != "$version" ]]; then
  echo "目标虚拟环境的 Python 版本与源环境不一致" >&2
  exit 2
fi
uv pip install --python .venv/bin/python --no-deps -r .nous-requirements.txt
.venv/bin/python -IB -c 'from importlib.metadata import version; print("ComfyUI runtime torch", version("torch"))'
mv .nous-preparing .nous-prepared
