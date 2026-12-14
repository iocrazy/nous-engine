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
from pathlib import Path

import httpx

from src.config import get_settings

_VERSION = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
_MIN_BASALT = (0, 7, 3)
VLLM_BASELINE = "v0.28.0"
_API = "https://api.github.com/repos/jesdga95/basalt/releases"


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
        return Path(get_settings().NOUS_RUNTIME_ROOT) / self.id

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
            if not (target / ".nous-installed").is_file():
                if target.exists():
                    shutil.rmtree(target)
                self.prepare(target, release)
                (target / ".nous-installed").touch()
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                link = Path(tmp) / "current"
                link.symlink_to(release.version, target_is_directory=True)
                link.replace(root / "current")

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
        url = f"https://github.com/jesdga95/basalt/releases/download/{release.version}/{release.asset}"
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
        if version is not None and not _VERSION.fullmatch(version):
            raise ValueError("版本须为 vX.Y.Z")
        suffix = f"/{version[1:]}" if version else ""
        response = httpx.get(f"https://pypi.org/pypi/vllm{suffix}/json", timeout=10)
        response.raise_for_status()
        info = response.json()
        tag = f"v{info['info']['version']}"
        match = _VERSION.fullmatch(tag)
        if not match or (version and version != tag) or tuple(map(int, match.groups())) < (0, 28, 0):
            raise RuntimeError("Nous Engine 需要 vLLM v0.28.0 或更新的正式版本")
        if not any(asset["packagetype"] == "bdist_wheel" and not asset["yanked"] for asset in info["urls"]):
            raise RuntimeError("PyPI 上没有该版本的可用 vLLM wheel")
        return RuntimeRelease(tag)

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


VLLM_RUNTIME = VLLMInstaller()
INSTALLERS = {installer.id: installer for installer in (BasaltInstaller(), VLLM_RUNTIME)}
