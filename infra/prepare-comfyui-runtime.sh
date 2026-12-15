#!/usr/bin/env bash
set -euo pipefail

[[ $# -eq 1 ]] || { echo "用法: $0 <已验证的 ComfyUI 目录>" >&2; exit 2; }
[[ $EUID -ne 0 ]] || { echo "请用 ComfyUI 的服务用户运行" >&2; exit 2; }
src="$(realpath "$1")"
runtime_root="${NOUS_RUNTIME_ROOT:-/media/heygo/program/apps/nous-engine/runtimes}"
source_version="$(sed -nE "s/^__version__ = \"([0-9.]+)\"$/\1/p" "$src/comfyui_version.py")"
version="${NOUS_RUNTIME_VERSION:-v$source_version}"
[[ "$version" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(\.post[0-9]+)?$ ]] || exit 2
target="$(realpath -m "$runtime_root/comfyui/$version")"
state="${NOUS_COMFY_STATE_ROOT:-/media/heygo/storage/nous/comfyui}"
models="${NOUS_COMFY_MODELS_ROOT:-/media/heygo/storage/models/nous/comfyui}"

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

"$(dirname "${BASH_SOURCE[0]}")/rebuild-runtime-venv.sh" "$src/.venv" "$target"
cd "$target"
.venv/bin/python -IB -c 'from importlib.metadata import version; print("ComfyUI runtime torch", version("torch"))'
mv .nous-preparing .nous-prepared
