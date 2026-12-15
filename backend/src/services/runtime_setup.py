import sys
from pathlib import Path

from src.config import get_settings

from src.services.inference.runtime_install import (
    INSTALLERS,
    SGLANG_OMNI_RUNTIME,
    VLLM_RUNTIME,
    PreparedRuntimeInstaller,
    RuntimeRelease,
    VLLM_BASELINE,
    runtime_path,
)


def ensure_sglang_omni(install: bool) -> None:
    if install and SGLANG_OMNI_RUNTIME.installed() is None:
        SGLANG_OMNI_RUNTIME.install(SGLANG_OMNI_RUNTIME.release())
    SGLANG_OMNI_RUNTIME.verify(SGLANG_OMNI_RUNTIME.selected_directory())


def check_tts_sources() -> None:
    settings = get_settings()
    root = runtime_path("tts").resolve()
    sources = (
        (Path(settings.COSYVOICE_REPO_PATH) / "cosyvoice").resolve(),
        (Path(settings.INDEXTTS_REPO_PATH) / "indextts").resolve(),
    )
    if not all(path.is_dir() and path.is_relative_to(root) for path in sources):
        raise SystemExit("TTS 生产源码尚未就绪，请准备 CosyVoice 和 IndexTTS 并核对 REPOS_ROOT")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "select-prepared" and 1 <= len(args) <= 2:
        runtime = INSTALLERS.get(args[0])
        if not isinstance(runtime, PreparedRuntimeInstaller):
            raise SystemExit("未知的预备运行时")
        runtime.install(runtime.release(args[1] if len(args) > 1 else None))
    elif command in {"ensure-vllm", "check-vllm"}:
        if command == "ensure-vllm" and VLLM_RUNTIME.installed() is None:
            VLLM_RUNTIME.install(RuntimeRelease(VLLM_BASELINE))
        if VLLM_RUNTIME.installed() is None:
            raise SystemExit("vLLM 运行时缺失，请先执行 bootstrap.sh --stage deps")
        destination = VLLM_RUNTIME.selected_directory()
        VLLM_RUNTIME.verify(destination, destination.name)
    elif command in {"ensure-sglang-omni", "check-sglang-omni"}:
        ensure_sglang_omni(install=command == "ensure-sglang-omni")
    elif command == "check-tts-sources":
        check_tts_sources()
    elif command == "vllm-python" and VLLM_RUNTIME.installed():
        print(VLLM_RUNTIME.selected_directory() / VLLM_RUNTIME.executable)
    else:
        raise SystemExit("vLLM 运行时未安装或命令无效")
