#!/usr/bin/env bash
# 准备 Fish 官方推理服务端(fish-speech)的运行目录 —— Fish Audio Drama 3 用它起服务
# (backend/src/services/inference/tts_fish.py 的 FishSpeechAdapter)。
#
# 为什么不是 SGLang-Omni:2026-12-17 真机实测,SGLang-Omni main 对 Drama 3 只支持单角色
# (`only speaker 0 is supported`),而多角色是这个模型的主用途;官方服务端支持 0–15 号角色,
# 显存还少 4 GiB。见 docs/superpowers/specs/2026-12-17-tts-all-in-one-design.md。
#
# 钉的是**实测过的那一个提交**。换提交 = 重新跑 backend/tests/manual/verify_fish_drama3.py
# 并重新量显存(models.d/fishaudio_drama3.yaml 的 vram_mb)。
set -euo pipefail

[[ $# -eq 0 && $EUID -ne 0 ]] || { echo "用法: $0   (不带参数,不用 root)" >&2; exit 2; }

FISH_SPEECH_COMMIT="0f8a12e8a651062fdee9c33a894bdccd3a8513f1"
FISH_SPEECH_REPO="https://github.com/fishaudio/fish-speech.git"
root="${NOUS_RUNTIME_ROOT:-/media/heygo/program/apps/nous-engine/runtimes}"
target="$(realpath -m "$root/fish-speech/v3.0.0")"

# uv 在生产机上是 linuxbrew 装的,非交互 shell 的 PATH 里没有(同 deploy.sh)。
export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
command -v uv >/dev/null || { echo "找不到 uv" >&2; exit 1; }
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2 UV_LINK_MODE=copy

if [[ -e "$target" && ! -f "$target/.nous-preparing" ]]; then
  echo "目标运行目录已存在: $target" >&2
  exit 2
fi

mkdir -p "$target"
touch "$target/.nous-preparing"
cd "$target"
if [[ ! -d .git ]]; then
  git init -q
  git remote add origin "$FISH_SPEECH_REPO"
fi
git fetch -q --depth 1 origin "$FISH_SPEECH_COMMIT"
git checkout -q FETCH_HEAD
[[ "$(git rev-parse HEAD)" == "$FISH_SPEECH_COMMIT" ]] || { echo "检出的不是钉住的提交" >&2; exit 1; }

# pyaudio 只给命令行客户端本地播放用,编译要系统的 portaudio 头文件;服务端用不到,跳过。
uv sync --python 3.12 --extra cu129 --no-install-package pyaudio

CUDA_VISIBLE_DEVICES="" .venv/bin/python -c \
  'import fish_speech, torch; print("fish-speech OK, torch", torch.__version__)'
[[ -f tools/api_server.py ]] || { echo "缺少 tools/api_server.py" >&2; exit 1; }

mv .nous-preparing .nous-prepared
[[ -e ../current ]] || ln -sfn v3.0.0 ../current
echo "完成: $target   (current -> $(readlink ../current))"
