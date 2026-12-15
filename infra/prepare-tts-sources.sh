#!/usr/bin/env bash
set -euo pipefail

[[ $# -eq 1 && $EUID -ne 0 ]] || { echo "用法: $0 <CosyVoice 和 index-tts 源码所在目录>" >&2; exit 2; }
src="$(realpath "$1")"
target="$(realpath -m "${NOUS_RUNTIME_ROOT:-/media/heygo/program/apps/nous-engine/runtimes}/tts")"
[[ "$target/" != "$src/"* && "$src/" != "$target/"* ]] || exit 2
[[ -d "$src/CosyVoice/cosyvoice" && -d "$src/index-tts/indextts" ]] || exit 2
for name in CosyVoice index-tts; do
  if [[ -e "$target/$name" ]]; then
    [[ -d "$target/$name/.git" ]] || exit 2
    continue
  fi
  mkdir -p "$target"
  staging="$(mktemp -d "$target/.prepare-$name.XXXXXX")"
  rsync -a --exclude='/.venv/' --exclude='*.safetensors' --exclude='*.ckpt' \
    --exclude='*.pth' --exclude='*.log' "$src/$name/" "$staging/"
  mv -T "$staging" "$target/$name"
done
