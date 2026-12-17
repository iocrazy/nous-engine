from __future__ import annotations

import fcntl
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import httpx

from src.config import get_settings

_VERSION = re.compile(r"v(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?")
_MIN_BASALT = (0, 7, 3)
VLLM_BASELINE = "v0.28.0"
_BASALT_REPO = "jesdga95/basalt"
_API = f"https://api.github.com/repos/{_BASALT_REPO}/releases"
_BASALT_RELEASES = f"https://github.com/{_BASALT_REPO}/releases"


def runtime_path(runtime_id: str) -> Path:
    return Path(get_settings().NOUS_RUNTIME_ROOT) / runtime_id


@dataclass(frozen=True)
class RuntimeRelease:
    version: str


@dataclass(frozen=True)
class Release(RuntimeRelease):
    asset: str
    size: int
    digest: str


class RuntimeInstaller:
    id: str
    name: str
    executable: str

    @property
    def root(self) -> Path:
        return runtime_path(self.id)

    def selected_directory(self) -> Path:
        path = self.root / "current"
        try:
            target = path.readlink()
        except FileNotFoundError:
            return path
        if len(target.parts) != 1 or not _VERSION.fullmatch(target.name):
            raise RuntimeError(f"{self.name} 当前版本链接无效")
        return self.root / target

    def installed(self) -> str | None:
        selected = self.selected_directory()
        if _VERSION.fullmatch(selected.name) and (selected / self.executable).is_file():
            return selected.name
        return None

    def install(self, release: RuntimeRelease) -> None:
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".runtime.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"请先卸载 {self.name} 模型，或等待当前安装完成") from exc
            if self.installed() == release.version:
                return
            target = root / release.version
            self._prepare_version(target, release)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                link = Path(tmp) / "current"
                link.symlink_to(release.version, target_is_directory=True)
                link.replace(root / "current")

    def locked(self) -> bool:
        try:
            with (self.root / ".runtime.lock").open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except FileNotFoundError:
            return False
        except BlockingIOError:
            return True
        return False

    def _prepare_version(self, target: Path, release: RuntimeRelease) -> None:
        if not (target / ".nous-installed").is_file():
            if target.exists():
                shutil.rmtree(target)
            self.prepare(target, release)
            (target / ".nous-installed").touch()

    def _pypi_release(
        self, version: str | None, minimum: tuple[int, int, int],
    ) -> RuntimeRelease:
        if version is not None and not _VERSION.fullmatch(version):
            raise ValueError("版本须为 vX.Y.Z")
        suffix = f"/{version[1:]}" if version else ""
        response = httpx.get(f"https://pypi.org/pypi/{self.id}{suffix}/json", timeout=10)
        response.raise_for_status()
        info = response.json()
        tag = f"v{info['info']['version']}"
        match = _VERSION.fullmatch(tag)
        if not match or (version and version != tag) or tuple(map(int, match.groups())) < minimum:
            raise RuntimeError(f"{self.name} 版本不符合当前支持范围")
        if not any(asset["packagetype"] == "bdist_wheel" and not asset["yanked"] for asset in info["urls"]):
            raise RuntimeError(f"PyPI 上没有该版本的可用 {self.name} wheel")
        return RuntimeRelease(tag)

    @staticmethod
    def _environment() -> dict[str, str]:
        env = os.environ.copy()
        for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        return env

    @staticmethod
    def _run(cwd: Path, env: dict[str, str], *args: str) -> str:
        try:
            return subprocess.run(
                args, cwd=cwd, env=env, capture_output=True, text=True, check=True, timeout=1800,
            ).stdout
        except subprocess.CalledProcessError as exc:
            raise RuntimeError((exc.stderr or exc.stdout or str(exc)).strip()[-1000:]) from exc


class _AssetDigest(HTMLParser):
    def __init__(self, filename: str):
        super().__init__()
        self.label = f"Copy to clipboard digest for {filename}"
        self.digest: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "clipboard-copy" and values.get("aria-label") == self.label:
            value = values.get("value") or ""
            if re.fullmatch(r"sha256:[a-f0-9]{64}", value):
                self.digest = value.removeprefix("sha256:")


class BasaltInstaller(RuntimeInstaller):
    id = "basalt"
    name = "Basalt"
    executable = "bin/basalt"

    def release(self, version: str | None = None) -> Release:
        if version is not None and not _VERSION.fullmatch(version):
            raise ValueError("版本须为 vX.Y.Z")
        arch = {"x86_64": "x64", "aarch64": "arm64"}.get(platform.machine())
        if platform.system() != "Linux" or not arch:
            raise RuntimeError("Basalt 页面安装支持 Linux x86-64 和 ARM64")
        suffix = f"tags/{version}" if version else "latest"
        response = httpx.get(f"{_API}/{suffix}", timeout=10)
        rate_limited = response.status_code == 429 or (
            response.status_code == 403
            and (response.headers.get("x-ratelimit-remaining") == "0" or "retry-after" in response.headers)
        )
        if rate_limited:
            return self._web_release(version, arch)
        response.raise_for_status()
        info = response.json()
        tag = info["tag_name"]
        match = _VERSION.fullmatch(tag)
        if not match or info["draft"] or info["prerelease"] or (version and version != tag):
            raise RuntimeError("GitHub 未返回请求的 Basalt 正式版本")
        if tuple(map(int, match.groups())) < _MIN_BASALT:
            raise RuntimeError("Nous Engine 需要 Basalt v0.7.3 或更新版本")
        filename = f"basalt-{tag}-linux-{arch}.tar.gz"
        for asset in info["assets"]:
            digest = asset.get("digest") or ""
            if asset["name"] == filename and re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
                return Release(tag, filename, asset["size"], digest.removeprefix("sha256:"))
        raise RuntimeError("Basalt 发行版缺少当前平台的安装包或 SHA-256")

    @staticmethod
    def _web_release(version: str | None, arch: str) -> Release:
        latest = httpx.get(f"{_BASALT_RELEASES}/latest", follow_redirects=False, timeout=10)
        if latest.status_code not in (301, 302, 307, 308) or "location" not in latest.headers:
            latest.raise_for_status()
            raise RuntimeError("GitHub 未返回 Basalt 正式版本")
        target = latest.url.join(latest.headers["location"])
        prefix = f"/{_BASALT_REPO}/releases/tag/"
        tag = target.path.removeprefix(prefix)
        match = _VERSION.fullmatch(tag)
        if target.scheme != "https" or target.host != "github.com" or not match:
            raise RuntimeError("GitHub 未返回 Basalt 正式版本")
        if version is not None and tag != version:
            raise RuntimeError("Basalt 的最新发行版已变化，请重新检查版本")
        if tuple(map(int, match.groups())) < _MIN_BASALT:
            raise RuntimeError("Nous Engine 需要 Basalt v0.7.3 或更新版本")
        filename = f"basalt-{tag}-linux-{arch}.tar.gz"
        assets = httpx.get(f"{_BASALT_RELEASES}/expanded_assets/{tag}", timeout=10)
        assets.raise_for_status()
        parser = _AssetDigest(filename)
        parser.feed(assets.text)
        if parser.digest is None:
            raise RuntimeError("Basalt 发行版缺少当前平台的安装包或 SHA-256")
        package = httpx.head(f"{_BASALT_RELEASES}/download/{tag}/{filename}", follow_redirects=True, timeout=10)
        package.raise_for_status()
        size = int(package.headers.get("content-length", "0"))
        if size <= 0:
            raise RuntimeError("GitHub 未返回 Basalt 安装包大小")
        return Release(tag, filename, size, parser.digest)

    def prepare(self, destination: Path, release: Release) -> None:
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staging = Path(tmp)
            self._download(release, staging / release.asset)
            with tarfile.open(staging / release.asset) as archive:
                archive.extractall(staging, filter="data")
            package = staging / release.asset.removesuffix(".tar.gz")
            if not (package / self.executable).is_file():
                raise RuntimeError("Basalt 安装包目录结构无效")
            package.rename(destination)
        env = self._environment()
        if (destination / "uv.lock").is_file() and (destination / "pyproject.toml").is_file():
            self._run(destination, env, "uv", "sync", "--locked")
        else:
            self._run(destination, env, "uv", "venv", "--python", "3.13", ".venv")
            self._run(destination, env, "uv", "pip", "install", "--python", ".venv/bin/python",
                      "-r", "requirements.txt")
        self._run(destination, env, "uv", "pip", "install", "--python", ".venv/bin/python",
                  "nvidia-cuda-runtime>=13,<14", "nvidia-cublas>=13,<14")
        cuda_lib = next(destination.glob(".venv/lib/python*/site-packages/nvidia/cu13/lib"), None)
        if cuda_lib is None:
            raise RuntimeError("Basalt 的 CUDA 13 运行库未安装")
        (destination / "cuda-libs").symlink_to(cuda_lib.relative_to(destination), target_is_directory=True)
        env["LD_LIBRARY_PATH"] = str(cuda_lib)
        version = self._run(destination, env, str(destination / self.executable), "--version")
        if version.strip() != release.version:
            raise RuntimeError("Basalt 二进制版本与发行包不一致")

    @staticmethod
    def _download(release: Release, archive: Path) -> None:
        digest = hashlib.sha256()
        size = 0
        url = f"{_BASALT_RELEASES}/download/{release.version}/{release.asset}"
        with httpx.stream("GET", url, follow_redirects=True, timeout=30) as response, archive.open("wb") as output:
            response.raise_for_status()
            for chunk in response.iter_bytes(1024 * 1024):
                size += len(chunk)
                if size > release.size:
                    raise RuntimeError("Basalt 安装包大小异常")
                digest.update(chunk)
                output.write(chunk)
        if size != release.size or digest.hexdigest() != release.digest:
            raise RuntimeError("Basalt 安装包 SHA-256 校验失败")


class VLLMInstaller(RuntimeInstaller):
    id = "vllm"
    name = "vLLM"
    executable = ".venv/bin/python"

    def release(self, version: str | None = None) -> RuntimeRelease:
        return self._pypi_release(version, minimum=(0, 28, 0))

    def prepare(self, destination: Path, release: RuntimeRelease) -> None:
        destination.mkdir()
        env = self._environment()
        self._run(destination, env, "uv", "venv", "--python", "3.13", ".venv")
        transformers = "transformers==5.16.1" if release.version == VLLM_BASELINE else "transformers>=5.16.1"
        self._run(
            destination, env, "uv", "pip", "install", "--no-build", "--python", self.executable,
            f"vllm=={release.version[1:]}", transformers, "soundfile>=0.12", "av>=13", "librosa>=0.10",
        )
        self.verify(destination, release.version)

    def verify(self, destination: Path, expected: str) -> None:
        env = {**self._environment(), "CUDA_VISIBLE_DEVICES": ""}
        check = "import sys, vllm; assert vllm.__version__ == sys.argv[1], repr(vllm.__version__)"
        self._run(destination, env, str(destination / self.executable), "-I", "-c", check, expected[1:])


class SGLangInstaller(RuntimeInstaller):
    id = "sglang"
    name = "SGLang"
    executable = ".venv/bin/python"

    def release(self, version: str | None = None) -> RuntimeRelease:
        return self._pypi_release(version, minimum=(0, 5, 12))

    def prepare(self, destination: Path, release: RuntimeRelease) -> None:
        destination.mkdir()
        env = self._environment()
        self._run(destination, env, "uv", "venv", "--python", "3.12", ".venv")
        self._run(destination, env, "uv", "pip", "install", "--python", self.executable,
                  f"sglang=={release.version[1:]}")
        check = "from importlib.metadata import version; import sys; assert version('sglang') == sys.argv[1]"
        self._run(destination, env, str(destination / self.executable), "-I", "-c", check, release.version[1:])


class SGLangOmniInstaller(RuntimeInstaller):
    id = "sglang-omni"
    name = "SGLang Omni"
    executable = ".venv/bin/sgl-omni"
    provisioning = "pinned"
    provisioning_label = "生产固定版本"
    pinned_version = "v0.1.0"

    def release(self, version: str | None = None) -> RuntimeRelease:
        if version not in (None, self.pinned_version):
            raise ValueError(f"SGLang Omni 的生产配置要求 {self.pinned_version}")
        return RuntimeRelease(self.pinned_version)

    def prepare(self, destination: Path, release: RuntimeRelease) -> None:
        destination.mkdir()
        script = Path(__file__).resolve().parents[4] / "infra/moss-asr/setup.sh"
        env = {**self._environment(), "NOUS_OMNI_RUNTIME_DIR": str(destination)}
        self._run(destination, env, "bash", str(script))
        self.verify(destination)

    def verify(self, destination: Path) -> None:
        if not (destination / self.executable).is_file():
            raise RuntimeError("SGLang Omni 缺失，请在引擎库安装或执行 bootstrap.sh --stage deps")
        env = {**self._environment(), "CUDA_VISIBLE_DEVICES": ""}
        self._run(destination, env, str(destination / ".venv/bin/python"),
                  "-I", "-c", "import sglang_omni")


class PreparedRuntimeInstaller(RuntimeInstaller):
    executable = ".venv/bin/python"
    provisioning_label = "由部署流程准备版本"
    provisioning = "prepared"

    def __init__(self, runtime_id: str, name: str, required_file: str):
        self.id = runtime_id
        self.name = name
        self.required_file = required_file

    def _is_prepared(self, path: Path) -> bool:
        return (
            (path / ".nous-prepared").is_file()
            and (path / self.executable).is_file()
            and (path / self.required_file).is_file()
        )

    def release(self, version: str | None = None) -> RuntimeRelease:
        if version is not None:
            if not _VERSION.fullmatch(version) or not self._is_prepared(self.root / version):
                raise ValueError(f"{self.name} {version} 尚未准备")
            return RuntimeRelease(version)
        candidates = []
        for path in self.root.glob("v*"):
            match = _VERSION.fullmatch(path.name)
            if match and self._is_prepared(path):
                post = path.name.partition(".post")[2]
                candidates.append((tuple(map(int, match.groups())) + (int(post) if post else -1,), path.name))
        if not candidates:
            raise RuntimeError(f"{self.name} 暂无已准备的版本")
        return RuntimeRelease(max(candidates)[1])

    def _prepare_version(self, target: Path, release: RuntimeRelease) -> None:
        if not self._is_prepared(target):
            raise RuntimeError(f"{self.name} {release.version} 尚未准备")


VLLM_RUNTIME = VLLMInstaller()
SGLANG_RUNTIME = SGLangInstaller()
SGLANG_OMNI_RUNTIME = SGLangOmniInstaller()
COMFYUI_RUNTIME = PreparedRuntimeInstaller("comfyui", "ComfyUI", "main.py")
STRATA_RUNTIME = PreparedRuntimeInstaller("strata", "Strata", "engine/strata")
# Fish 官方推理服务端(Drama 3 用);由 infra/prepare-fish-speech-runtime.sh 准备。
FISH_SPEECH_RUNTIME = PreparedRuntimeInstaller("fish-speech", "Fish Speech", "tools/api_server.py")
INSTALLERS = {
    installer.id: installer
    for installer in (
        BasaltInstaller(), VLLM_RUNTIME, SGLANG_RUNTIME, SGLANG_OMNI_RUNTIME,
        STRATA_RUNTIME, COMFYUI_RUNTIME, FISH_SPEECH_RUNTIME,
    )
}
