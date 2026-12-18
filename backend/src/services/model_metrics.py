"""Read-only resource snapshots for loaded engines."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml

from src.services.vllm_metrics import fetch_instance

logger = logging.getLogger(__name__)


def gpu_usage(processes: dict, units: dict[str, str]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for rows in processes.values():
        for proc in rows:
            name = proc.get("model_name")
            if not name and units:
                # Basalt is started by systemd, outside the backend's process tree.
                try:
                    group = Path(f"/proc/{proc['pid']}/cgroup").read_text()
                    name = units.get(group.strip().rsplit("/", 1)[-1])
                except OSError:
                    continue
            if name:
                totals[name] = totals.get(name, 0) + proc["used_gpu_memory_mb"]
    return totals


def _asr_limit(path: Path) -> int | None:
    config = yaml.safe_load(path.read_text())
    for stage in config["stages"]:
        if stage["name"] == "asr":
            return stage["factory_args"].get("max_running_requests")
    return None


def _basalt(text: str) -> dict:
    values = {}
    for key, value in re.findall(r"^basalt_(\w+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", text, re.M):
        values[key] = int(float(value))
    capacity = values.get("kv_cache_capacity_tokens")
    used = values.get("kv_cache_used_tokens")
    return {
        "running": values.get("requests_running"),
        "waiting": values.get("requests_waiting"),
        "limit": values.get("request_slots"),
        "kv_tokens": capacity,
        "kv_fraction": used / capacity if capacity and used is not None else None,
    }


async def read_model(name: str, adapter, client: httpx.AsyncClient) -> dict:
    runtime = getattr(adapter, "runtime_id", None)
    if runtime == "shot-boundary":
        return {"limit": 1, "kv_applicable": False}
    result = {"context": getattr(adapter, "max_model_len", None)}
    try:
        if runtime in ("vllm", "wemm-video"):
            result["limit"] = getattr(adapter, "max_num_seqs", None) or adapter._max_num_seqs
            snapshot = await fetch_instance(name, adapter._port, timeout=1)
            stats = snapshot.stats
            result.update(running=stats.get("running"), waiting=stats.get("waiting"),
                          kv_fraction=stats.get("kv_cache_usage_perc"))
            capacity = snapshot.config.get("kv_cache_size_tokens")
            if capacity and capacity.isdigit():
                result["kv_tokens"] = int(capacity)
        elif runtime in ("basalt", "sglang-omni"):
            url = urlsplit(adapter.base_url)
            if url.hostname not in ("localhost", "127.0.0.1") or not url.port:
                return result
            base = f"http://127.0.0.1:{url.port}"
            if runtime == "basalt":
                response = await client.get(f"{base}/metrics?format=prometheus")
                result.update(_basalt(response.raise_for_status().text))
            else:
                result["limit"] = await asyncio.to_thread(_asr_limit, adapter._config_path)
                response = await client.get(f"{base}/model_info")
                for stage in response.raise_for_status().json()["results"]:
                    if stage["stage"] == "asr":
                        data = stage["data"]
                        result.update(running=data.get("running_batch_size"),
                                      waiting=data.get("waiting_queue_size"))
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        logger.debug("Incomplete model metrics for %s", name, exc_info=True)
    return {key: value for key, value in result.items()
            if isinstance(value, (float, int)) and math.isfinite(value) and value >= 0}
