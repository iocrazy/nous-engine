"""fish-speech 运行时:由 infra/prepare-fish-speech-runtime.sh 准备,引擎只认已准备好的版本。"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.services.inference import runtime_install
from src.services.inference.runtime_install import FISH_SPEECH_RUNTIME, INSTALLERS

SCRIPT = Path(__file__).resolve().parents[2] / "infra" / "prepare-fish-speech-runtime.sh"
COMMIT = "0f8a12e8a651062fdee9c33a894bdccd3a8513f1"


def _prepare(root: Path, version: str = "v3.0.0", *, server: bool = True) -> Path:
    path = root / version
    (path / ".venv" / "bin").mkdir(parents=True)
    (path / ".venv" / "bin" / "python").touch()
    if server:
        (path / "tools").mkdir()
        (path / "tools" / "api_server.py").touch()
    (path / ".nous-prepared").touch()
    return path


def test_the_runtime_is_registered():
    assert INSTALLERS["fish-speech"] is FISH_SPEECH_RUNTIME
    assert FISH_SPEECH_RUNTIME.name == "Fish Speech"
    assert FISH_SPEECH_RUNTIME.executable == ".venv/bin/python"
    assert FISH_SPEECH_RUNTIME.required_file == "tools/api_server.py"


def test_a_prepared_version_is_selectable(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_install.PreparedRuntimeInstaller, "root", tmp_path)
    _prepare(tmp_path)
    assert FISH_SPEECH_RUNTIME.release().version == "v3.0.0"


def test_a_version_without_the_server_script_is_not_prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_install.PreparedRuntimeInstaller, "root", tmp_path)
    _prepare(tmp_path, server=False)
    with pytest.raises(RuntimeError):
        FISH_SPEECH_RUNTIME.release()


def test_the_prepare_script_pins_what_was_verified():
    """2026-12-17 真机验证的是这一个提交 + 这套装法;换任何一样都要重新实测显存与多角色。"""
    text = SCRIPT.read_text()
    assert COMMIT in text
    assert "--extra cu129" in text
    # pyaudio 只给命令行客户端播放用,要系统 portaudio 头文件(生产机没装、也没有装它的 sudo)。
    assert "--no-install-package pyaudio" in text
    assert "fish-speech/v3.0.0" in text
    assert text.rstrip().splitlines()[-1].startswith("echo")
    assert "mv .nous-preparing .nous-prepared" in text
