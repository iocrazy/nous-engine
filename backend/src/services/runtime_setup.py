import sys

from src.services.inference.runtime_install import VLLM_RUNTIME, RuntimeRelease, VLLM_BASELINE


if __name__ == "__main__":
    command, = sys.argv[1:]
    if command == "ensure-vllm":
        if VLLM_RUNTIME.installed() is None:
            VLLM_RUNTIME.install(RuntimeRelease(VLLM_BASELINE))
        destination = VLLM_RUNTIME.selected_directory()
        VLLM_RUNTIME.verify(destination, destination.name)
    elif command == "vllm-python" and VLLM_RUNTIME.installed():
        print(VLLM_RUNTIME.selected_directory() / VLLM_RUNTIME.executable)
    else:
        raise SystemExit("vLLM 运行时未安装或命令无效")
