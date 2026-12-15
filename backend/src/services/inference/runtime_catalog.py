from __future__ import annotations

import json
import sys
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path

from src.config import get_settings
from src.services.inference.runtime_install import INSTALLERS, STRATA_RUNTIME


def strata_version() -> str | None:
    root = STRATA_RUNTIME.selected_directory()
    if not (root / "engine/strata").is_file():
        return None
    try:
        value = json.loads((root / "engine/BUILD.json").read_text()).get("version")
    except (OSError, ValueError, AttributeError):
        return None
    return str(value) if isinstance(value, str) else None


def omni_version(venv: Path) -> str | None:
    if not (venv / "bin/sgl-omni").is_file():
        return None
    locations = list(venv.glob("lib/python*/site-packages"))
    for package in distributions(name="sglang-omni", path=locations):
        return package.version
    return None


def tts_version() -> str | None:
    try:
        return f"PyTorch {version('torch')}"
    except PackageNotFoundError:
        return None


def runtime_overview() -> list[dict]:
    entries = [
        {"id": key, "name": item.name, "path": str(item.root),
         "installed_version": item.installed(), "provisioning": getattr(item, "provisioning", "release"),
         "provisioning_label": getattr(item, "provisioning_label", None),
         "pinned_version": getattr(item, "pinned_version", None), "locked": item.locked()}
        for key, item in INSTALLERS.items()
    ]
    entries.append({
        "id": "tts", "name": "TTS Runner", "path": str(Path(sys.prefix)),
        "installed_version": tts_version(), "provisioning": "deployment",
        "provisioning_label": "后端环境与语音模型依赖管理",
        "source_path": get_settings().REPOS_ROOT,
    })
    return entries
