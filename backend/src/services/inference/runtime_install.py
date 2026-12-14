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
_API = "https://api.github.com/repos/jesdga95/basalt/releases"


@dataclass(frozen=True)
class Release:
    version: str
    asset: str
    size: int
    digest: str


@dataclass(frozen=True)
class BasaltInstaller:
    id: str
    name: str

    @property
    def root(self) -> Path:
        return Path(get_settings().LOCAL_MODELS_PATH) / "runtime" / self.id

    def installed(self) -> str | None:
        try:
            target = (self.root / "current").readlink()
        except OSError:
            return None
        if _VERSION.fullmatch(target.name) and (self.root / "current/bin/basalt").is_file():
            return target.name
        return None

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

    def install(self, release: Release) -> None:
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".runtime.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("请先卸载全部 Basalt 模型，或等待当前安装完成") from exc
            if self.installed() == release.version:
                return
            self._prepare_and_select(root, release)

    def _prepare_and_select(self, root: Path, release: Release) -> None:
        destination = root / release.version
        if not (destination / ".nous-installed").is_file():
            if destination.exists():
                shutil.rmtree(destination)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staging = Path(tmp)
                self._download(release, staging / release.asset)
                with tarfile.open(staging / release.asset) as archive:
                    archive.extractall(staging, filter="data")
                package = staging / release.asset.removesuffix(".tar.gz")
                if not (package / "bin/basalt").is_file():
                    raise RuntimeError("Basalt 安装包目录结构无效")
                package.rename(destination)
            env = os.environ.copy()
            for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "PYTHONPATH"):
                env.pop(key, None)
            try:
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
                version = self._run(destination, env, str(destination / "bin/basalt"), "--version")
                if version.strip() != release.version:
                    raise RuntimeError("Basalt 二进制版本与发行包不一致")
                (destination / ".nous-installed").touch()
            except subprocess.CalledProcessError as exc:
                raise RuntimeError((exc.stderr or exc.stdout).strip()[-1000:]) from exc
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            link = Path(tmp) / "current"
            link.symlink_to(release.version, target_is_directory=True)
            link.replace(root / "current")

    @staticmethod
    def _run(cwd: Path, env: dict[str, str], *args: str) -> str:
        return subprocess.run(
            args, cwd=cwd, env=env, capture_output=True, text=True, check=True, timeout=900,
        ).stdout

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


INSTALLERS = {"basalt": BasaltInstaller("basalt", "Basalt")}
