#!/usr/bin/env bash
# 把 Drama 3 的 ComfyUI 节点装进一个 ComfyUI 运行目录(默认是线上的 current)。
#
#   ./infra/install-drama3-comfy-node.sh [ComfyUI 运行目录]
#
# 只做两件事:补装 ComfyUI 环境里没有的依赖(--no-deps,不动任何已有的包),把节点目录拷进
# custom_nodes。不重启 ComfyUI、不改 systemd 单元 —— 节点要生效还需要单元带
# --disable-cuda-malloc 与两个 NOUS_* 环境变量(见 infra/systemd/nous-engine-comfyui.service),
# 之后 `enginectl restart comfyui`。
set -euo pipefail

[[ $EUID -ne 0 ]] || { echo "请用 ComfyUI 的服务用户运行" >&2; exit 2; }
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_root="${NOUS_RUNTIME_ROOT:-/media/heygo/program/apps/nous-engine/runtimes}"
target="$(realpath "${1:-$runtime_root/comfyui/current}")"
node_src="$here/comfy_nodes/nous_drama3"
python="$target/.venv/bin/python"

[[ -x "$python" && -r "$target/main.py" && -d "$target/custom_nodes" ]] ||
  { echo "不是 ComfyUI 运行目录: $target" >&2; exit 2; }
# uv 在生产机上是 linuxbrew 装的,非交互 shell 的 PATH 里没有(同 deploy.sh)。
export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
command -v uv >/dev/null || { echo "找不到 uv" >&2; exit 1; }

core='from importlib.metadata import version as v
print(" ".join(f"{p}={v(p)}" for p in ("torch", "torchaudio", "transformers", "numpy", "pydantic", "tokenizers")))'
before="$("$python" -IB -c "$core")"
uv pip install --python "$python" --no-deps -r "$node_src/requirements.txt"
after="$("$python" -IB -c "$core")"
[[ "$before" == "$after" ]] || { echo "ComfyUI 的核心包被改动了: $before -> $after" >&2; exit 1; }

rm -rf "$target/custom_nodes/nous_drama3"
mkdir "$target/custom_nodes/nous_drama3"
cp "$node_src"/*.py "$node_src/requirements.txt" "$target/custom_nodes/nous_drama3/"
echo "已装到 $target/custom_nodes/nous_drama3(核心包未变: $after)"
