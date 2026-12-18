"""The node's decisions that need neither ComfyUI nor torch, so the backend's CI can test them."""
from __future__ import annotations

import json
import os

GIB = 1024**3
VRAM_BYTES = 42 * GIB
RAM_BYTES = 40 * GIB
MAX_SPEAKERS = 16


def ram_available_bytes() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def can_park_in_ram(available: int, headroom_gb: float) -> bool:
    """Parking copies the weights into RAM; refuse when that would squeeze the rest of the host."""
    return available - RAM_BYTES >= headroom_gb * GIB


def parse_references(raw: str) -> list[dict]:
    """``[{"file": "<name in ComfyUI's input directory>", "text": "...", "speaker": 0}]``."""
    if not raw or not raw.strip():
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"references is not valid JSON: {e}") from e
    if not isinstance(items, list):
        raise ValueError("references must be a JSON list")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each reference must be an object")
        name, text, speaker = item.get("file"), item.get("text"), item.get("speaker")
        if not isinstance(name, str) or not name or os.path.basename(name) != name or name.startswith("."):
            raise ValueError("reference file must be a plain file name in the input directory")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"reference {name} needs its transcript")
        if speaker is not None and (isinstance(speaker, bool) or not isinstance(speaker, int)
                                    or not 0 <= speaker < MAX_SPEAKERS):
            raise ValueError(f"reference {name}: speaker must be 0-{MAX_SPEAKERS - 1}")
        out.append({"file": name, "text": text.strip(), "speaker": speaker})
    return out
