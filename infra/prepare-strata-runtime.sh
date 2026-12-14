#!/usr/bin/env bash
set -euo pipefail

[[ $# -eq 1 && $EUID -ne 0 ]] || { echo "用法: $0 <已验证的 Strata 目录>" >&2; exit 2; }
src="$(realpath "$1")"
source_version="$(jq -er .version "$src/engine/BUILD.json")"
version="${NOUS_RUNTIME_VERSION:-v$source_version}"
[[ "$version" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(\.post[0-9]+)?$ ]] || exit 2
target="$(realpath -m "${NOUS_RUNTIME_ROOT:-/media/heygo/program/apps/nous-engine/runtimes}/strata/$version")"
[[ -x "$src/.venv/bin/python" && -x "$src/engine/strata" && -r "$src/engine/BUILD.json" ]] || exit 2
[[ "$target/" != "$src/"* && "$src/" != "$target/"* ]] || exit 2
if [[ -e "$target" && ! -f "$target/.nous-preparing" ]]; then
  echo "目标运行目录已存在: $target" >&2
  exit 2
fi

mkdir -p "$target"
touch "$target/.nous-preparing"
rsync -a --exclude='/.venv/' --exclude='/models/' --exclude='/build/' \
  --exclude='/build-*/' --exclude='*.log' "$src/" "$target/"
"$(dirname "${BASH_SOURCE[0]}")/rebuild-runtime-venv.sh" "$src/.venv" "$target"
cd "$target"
site="$(.venv/bin/python -IB -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
cuda_dir="$site/nvidia/cu13"
[[ -d "$cuda_dir/bin" && -e "$cuda_dir/lib/libcudart.so.13" ]] || {
  echo "Strata CUDA 运行库缺失" >&2
  exit 1
}
ln -sfn lib "$cuda_dir/lib64"
ln -sfn libcudart.so.13 "$cuda_dir/lib/libcudart.so"
ln -sfn "$(realpath --relative-to="$target" "$cuda_dir")" cuda
for executable in engine/strata engine/strata-vision; do
  [[ -x "$executable" ]] || continue
  libraries="$(LD_LIBRARY_PATH="$target/cuda/lib" ldd "$executable")"
  if [[ "$libraries" == *"not found"* ]]; then
    printf '%s\n' "$libraries" >&2
    exit 1
  fi
done
.venv/bin/python -IB -c 'import json; from pathlib import Path; print("Strata", json.loads(Path("engine/BUILD.json").read_text())["version"])'
mv .nous-preparing .nous-prepared
