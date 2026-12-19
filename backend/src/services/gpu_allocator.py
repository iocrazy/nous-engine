from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, Iterable

from src.gpu.detector import detect_gpus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GPUGroup:
    """A scheduling unit: one runner owns exactly one GPUGroup.

    Parsed from hardware.yaml (spec §3.2). Multi-GPU groups (nvlink=True)
    are NVLink-paired cards used together for tensor-parallel models.
    """

    id: str
    gpus: list[int]
    nvlink: bool
    role: str          # image / llm / tts
    vram_gb: int       # group total VRAM (sum across cards), not per-card


class GPUAllocator:
    def __init__(
        self,
        poll_fn: Callable[[], list[dict]] | None = None,
        hardware_config: dict | None = None,
        preferred_gpus: list[int] | None = None,
    ):
        if poll_fn is None:
            from src.services.gpu_monitor import poll_gpu_stats
            poll_fn = poll_gpu_stats
        self._poll = poll_fn
        # 在途预留(round-review C1):get_best_gpu 选卡后到权重真正占满显存有几十秒~分钟,
        # 这期间 nvidia-smi 反映不出第一个 load 的占用 → 两个并发 load 会双双落到同一张"最空"
        # 卡 → 第二个 OOM。选卡时原子登记 required_mb 到 _pending[gpu],候选评估时从 free_mb 扣掉;
        # load 完成/失败后 release_reservation 释放。gpu_index → 预留 mb 之和。
        self._pending: dict[int, int] = {}
        self._pending_lock = threading.Lock()
        # runner 子进程的 group 卡(gpus=[N])。get_best_gpu 优先在这些卡里选 ——
        # 否则 image runner「分配 gpu0」却把模型装到全局最空的 gpu1(撞常驻 LLM 那张卡),
        # 破坏 per-group 隔离。None = 不约束(主进程 allocator / 测试)。
        self._preferred_gpus = list(preferred_gpus) if preferred_gpus else None

        if hardware_config is None:
            from src.config import load_hardware_config
            hardware_config = load_hardware_config()
        self._groups: list[GPUGroup] = self._build_groups(hardware_config)

    # ------------------------------------------------------------------
    # Group topology (Lane A)
    # ------------------------------------------------------------------

    def _build_groups(self, hardware_config: dict) -> list[GPUGroup]:
        """Parse hardware.yaml groups[]. fail-soft: empty config →
        one single-card group per detected GPU; no GPUs → []."""
        raw = hardware_config.get("groups") or []
        if raw:
            groups: list[GPUGroup] = []
            for entry in raw:
                groups.append(
                    GPUGroup(
                        id=entry["id"],
                        gpus=list(entry["gpus"]),
                        nvlink=bool(entry.get("nvlink", False)),
                        role=entry.get("role", "image"),
                        vram_gb=int(entry.get("vram_gb", 0)),
                    )
                )
            return groups

        # Fallback: hardware.yaml missing / empty. Build one single-card
        # group per detected GPU so the rest of V1.5 still has a topology.
        detected = detect_gpus()
        if not detected:
            logger.warning(
                "hardware.yaml has no groups and no GPUs detected — "
                "GPUAllocator.groups() will be empty."
            )
            return []
        logger.warning(
            "hardware.yaml has no groups — falling back to %d detect-based "
            "single-card group(s).", len(detected),
        )
        return [
            GPUGroup(
                id=f"gpu{g.index}",
                gpus=[g.index],
                nvlink=False,
                role="image",
                vram_gb=int(g.vram_total_gb),
            )
            for g in detected
        ]

    def groups(self) -> list[GPUGroup]:
        """All GPU groups parsed from hardware.yaml (or detect fallback)."""
        return list(self._groups)

    def runner_count(self) -> int:
        """How many GPU Runner subprocesses to spawn = number of groups
        (spec §3.2: runner count is not hard-coded)."""
        return len(self._groups)

    def group_by_id(self, group_id: str) -> GPUGroup | None:
        for g in self._groups:
            if g.id == group_id:
                return g
        return None

    def group_for_role(self, role: str) -> GPUGroup | None:
        """First group whose role matches. Used by node dispatch to find
        the GPU group for an image / llm / tts node."""
        for g in self._groups:
            if g.role == role:
                return g
        return None

    def nvlink_groups(self) -> list[GPUGroup]:
        """Groups with nvlink=True. tensor-parallel model spec validation
        requires the model land on one of these (spec §1.3)."""
        return [g for g in self._groups if g.nvlink]

    def llm_group_gpus(self) -> list[int]:
        """GPU indices of the role:llm group — the data source that
        replaces vLLM's self-detection (spec §3.2). Empty if no llm group.
        Lane E consumes this; Lane A only provides it."""
        g = self.group_for_role("llm")
        return list(g.gpus) if g is not None else []

    # ------------------------------------------------------------------
    # Free-VRAM probing (unchanged — model_manager.py:319 + tests depend
    # on this surface; do not break it)
    # ------------------------------------------------------------------

    def get_best_gpu(
        self, required_vram_mb: float, *, reserve: bool = True, exclude: Iterable[int] = ()
    ) -> int:
        """装得下的卡里选最空的。preferred_gpus(runner group 卡)优先 —— 先在 group
        内找装得下的;group 内都装不下才 fallback 到全局(spill 出 group,打 warning),
        既守 per-group 隔离又不让大模型因卡太小而无处可装。

        `exclude`:不参与挑选的卡(主进程里 = 和 ComfyUI 共用的那张,见 ModelManager._resolve_placement)。

        reserve=True(默认):选中的卡上原子登记 required_vram_mb 到 _pending,并从后续候选
        评估里扣掉(防并发 load 撞卡,C1)。调用方 load 完成/失败后必须
        release_reservation(gpu, required_vram_mb)。reserve=False 用于纯查询探测(不占坑)。
        """
        with self._pending_lock:
            excluded = set(exclude)
            stats = [s for s in (self._poll() or []) if s["index"] not in excluded]
            if not stats:
                return -1

            def _effective_free(s: dict) -> int:
                # 真实 free 再扣掉在途预留 → 并发 load 看到的是"扣除彼此占坑后"的余量。
                return int(s["free_mb"]) - self._pending.get(s["index"], 0)

            def _pick(pool: list[dict]) -> int:
                cands = [(s["index"], _effective_free(s)) for s in pool if _effective_free(s) >= required_vram_mb]
                if not cands:
                    return -1
                cands.sort(key=lambda x: x[1], reverse=True)
                return cands[0][0]

            pick = -1
            if self._preferred_gpus is not None:
                in_group = [s for s in stats if s["index"] in self._preferred_gpus]
                pick = _pick(in_group)
                if pick < 0:
                    # group 内装不下 → spill 到全局(明确告警,这是隔离被打破的信号)。
                    pick = _pick(stats)
                    if pick >= 0:
                        logger.warning(
                            "get_best_gpu: group %s 内无卡可装 %.0fMB,spill 到 gpu %d(隔离被打破)",
                            self._preferred_gpus, required_vram_mb, pick,
                        )
            else:
                pick = _pick(stats)

            if pick >= 0 and reserve:
                self._reserve_locked(pick, required_vram_mb)
            return pick

    # 在途预留的加/减:**不持锁**的内部实现,三个公开方法都在同一把
    # `_pending_lock` 下调它(此前 get_best_gpu / release_reservation / 组版各写了
    # 一遍同样的加减,锁语义分散在三处)。
    def _reserve_locked(self, gpu_index: int, mb: float) -> None:
        if gpu_index is None or gpu_index < 0:
            return
        self._pending[gpu_index] = self._pending.get(gpu_index, 0) + int(mb)

    def _release_locked(self, gpu_index: int, mb: float) -> None:
        if gpu_index is None or gpu_index < 0:
            return
        remaining = self._pending.get(gpu_index, 0) - int(mb)
        if remaining > 0:
            self._pending[gpu_index] = remaining
        else:
            self._pending.pop(gpu_index, None)

    def release_reservation(self, gpu_index: int, required_vram_mb: float) -> None:
        """释放 get_best_gpu(reserve=True) 登记的在途预留(load 完成或失败后调用)。"""
        with self._pending_lock:
            self._release_locked(gpu_index, required_vram_mb)

    def reserve_gpus(self, gpu_indices: list[int], mb_per_gpu: float) -> None:
        """给一个 **GPU 组**(张量并行)在组内每张卡上登记在途预留。

        get_best_gpu 的 C1 预留只覆盖「allocator 自己选出来的单卡」;显式配了 `gpus`
        的模型压根不经过它 → 并发的 auto 选卡看不到这组卡即将被占满,会撞上来。
        每张卡登记 `mb_per_gpu`(= 模型总显存 / 卡数,TP 是均分)。
        必须与 release_gpus 成对调用。
        """
        with self._pending_lock:
            for idx in gpu_indices:
                self._reserve_locked(idx, mb_per_gpu)

    def release_gpus(self, gpu_indices: list[int], mb_per_gpu: float) -> None:
        """释放 reserve_gpus 登记的组预留(load 完成或失败后调用)。"""
        with self._pending_lock:
            for idx in gpu_indices:
                self._release_locked(idx, mb_per_gpu)

    def get_free_mb(self, gpu_index: int) -> int:
        stats = self._poll()
        for s in stats:
            if s["index"] == gpu_index:
                return s["free_mb"]
        return 0
