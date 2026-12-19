# WeMM-Video Sleep-on-Yield Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When GPU 1 yielding picks WeMM-Video, put its vLLM to sleep (weights to host RAM, ~2 s to wake) instead of killing it; the next load wakes it.

**Architecture:** `VLLMAdapter` gains opt-in sleep support (`--enable-sleep-mode`, `/sleep?level=1`, `/wake_up`). `ModelManager.yield_model` parks a sleep-capable idle model in a new `_parked` dict (not `_models`, so the data plane keeps seeing it as unloaded); `load_model` wakes a parked model inside the existing `room_for_load`. Parked processes are killed on expiry, low RAM, death, manual unload, shutdown, and config PATCHes.

**Tech Stack:** Python 3.13, FastAPI, httpx, psutil, pytest (+xdist).

**Spec:** `docs/superpowers/specs/2026-12-19-wemm-video-sleep-on-yield-design.md`

## Global Constraints

- Tests never start real inference or touch the GPU: mock `subprocess.Popen`; HTTP to vLLM goes through `adapter._client` replaced by `httpx.AsyncClient(transport=httpx.MockTransport(...))`.
- Sleep level is always 1. Never call level 2 (verified broken on production).
- Only `yield_model` parks. TTL expiry, `unload_model` (any `force`), and evictions kill as before.
- Parked models are NOT in `_models`: `is_loaded`, `loaded_model_ids`, `held_gb`, `idle_models_on`, readiness and TTL must not see them. Do not modify the five data-plane route modules.
- Lock order unchanged: model lock → card lock → `_SEM` → `_global_load_lock`.
- Settings (read at call time like the others in `gpu_yield.py`): `NOUS_GPU_PARK_SECONDS` default 1800 (≤0 = never park), `NOUS_GPU_PARK_MIN_FREE_RAM_GB` default 16.
- Timeouts: sleep 120 s, wake 60 s.
- User-visible text is Chinese; `status_detail` for a parked model: `已休眠:<reason> · <HH:MM 或 MM-DD HH:MM>,再次加载约几秒`.
- Backend tests: `DATABASE_URL=postgresql+asyncpg://heygo@127.0.0.1:5432/postgres uv run pytest tests -n 8` (two known macOS-only failures: `test_runner_install_blocks_old_working_directory`, `test_guard_refuses_signal_to_non_descendant`).
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A parked model must never be returned by `get_adapter`/`is_loaded`/`loaded_model_ids` (data plane would send requests to a sleeping vLLM) — Task 2 test `test_parked_model_is_not_loaded`.
2. Wake fails or the process died while parked → cold load still happens in the same `load_model` call, and the old process is killed first (never two WeMM processes on GPU 1) — Task 2 tests `test_wake_failure_falls_back_to_cold_load`, `test_dead_parked_process_is_cold_loaded`.
3. Cancellation during sleep/wake must not leave an entry in both or neither dict while the process is alive — Task 2 test `test_cancelled_wake_kills_and_forgets`.
4. Changing launch params / vram budget / gpu while parked must not wake with old params — Task 3 test `test_config_patch_discards_parked`.
5. Low host RAM while parked → parked process killed — Task 2 test `test_low_ram_kills_oldest_parked`.

---

### Task 1: Adapter sleep support + WeMM-Video yaml

**Files:**
- Modify: `backend/src/services/inference/base.py` (class attrs on `InferenceAdapter`)
- Modify: `backend/src/services/inference/llm_vllm.py` (`VLLMAdapter.__init__`, `load`, new methods)
- Modify: `backend/configs/models.d/wemm_video_35ba3b_nvfp4.yaml`
- Test: `backend/tests/test_vllm_sleep.py` (new)

**Interfaces:**
- Produces: `InferenceAdapter.supports_sleep -> bool` (base: property returning False); `InferenceAdapter.sleep_ram_gb: float = 0.0`.
- Produces on `VLLMAdapter`: kwargs `sleep_on_yield: bool = False`, `sleep_ram_gb: float = 0.0`; property `supports_sleep` = `sleep_on_yield and self.unload_frees_gpu`; `async def sleep(self) -> None`; `async def wake_up(self) -> None`; `def process_alive(self) -> bool` (managed process exists and `poll() is None`; adopted pid → `os.kill(pid, 0)` succeeds).
- `sleep()`: `POST {base_url}/sleep?level=1` timeout 120, `raise_for_status`, then `GET /is_sleeping` must return `{"is_sleeping": true}` else `RuntimeError`.
- `wake_up()`: `POST /wake_up` timeout 60, `raise_for_status`, `GET /is_sleeping` must be false else `RuntimeError`.

- [ ] **Step 1: Write failing tests** in `test_vllm_sleep.py`:
  - `test_sleep_flag_and_env_only_when_enabled`: build two `WeMMVideoAdapter`/`VLLMAdapter` instances (follow the Popen-mocking pattern in existing `tests/test_vllm_adapter*.py`), load with Popen mocked; with `sleep_on_yield=True` argv contains `--enable-sleep-mode` and env has `VLLM_SERVER_DEV_MODE == "1"`; with default, neither.
  - `test_supports_sleep_requires_managed_process`: `sleep_on_yield=True` but external (not managed) → `supports_sleep is False`.
  - `test_sleep_posts_level_1_and_checks_state`: MockTransport records requests; assert one `POST /sleep?level=1`, then `GET /is_sleeping`; when it answers `false`, `sleep()` raises `RuntimeError`.
  - `test_wake_up_checks_state`: `POST /wake_up` then `/is_sleeping` false → ok; true → `RuntimeError`; HTTP 500 → raises.
  - `test_wemm_video_yaml_sleeps_on_yield`: the yaml's params have `sleep_on_yield: true`, `sleep_ram_gb: 26`.
- [ ] **Step 2: Run** `uv run pytest tests/test_vllm_sleep.py -q` → FAIL.
- [ ] **Step 3: Implement.** Accept the two kwargs explicitly in `VLLMAdapter.__init__` (they must not fall into `**kwargs`). In `load`, after `merge_vllm_args`, append `--enable-sleep-mode` when enabled; set `env["VLLM_SERVER_DEV_MODE"] = "1"` when enabled. Yaml: add both params with a Chinese comment pointing to the spec.
- [ ] **Step 4: Run** the new tests and `tests/test_vllm_adapter*.py tests/test_wemm_video*.py` → PASS.
- [ ] **Step 5: Commit** `Let vLLM adapters sleep instead of exiting (opt-in, WeMM-Video)`.

### Task 2: Park on yield, wake on load

**Files:**
- Modify: `backend/src/services/model_manager.py`
- Modify: `backend/src/services/gpu_yield.py` (settings helpers only: `park_seconds()`, `park_min_free_ram_gb()`)
- Test: `backend/tests/test_model_manager_park.py` (new; reuse fakes/helpers style from `tests/test_model_manager_yield.py`)

**Interfaces:**
- Consumes: Task 1 adapter API.
- Produces on `ModelManager`:
  - `_parked: dict[str, ParkedModel]`; `ParkedModel` = small dataclass `(spec, adapter, gpu_index, gpu_indices, parked_at: float monotonic)`.
  - `def parked_model_ids(self) -> list[str]`; `def is_parked(self, model_id) -> bool`.
  - `async def discard_parked(self, model_id: str) -> bool` — takes the model lock, kills (adapter.unload in a thread, same cancellation discipline as `_unload_holding_lock`), removes; True if something was killed.
  - `async def discard_parked_on(self, card: int) -> list[str]` — discard every parked model whose cards include `card`; returns ids.
  - `yield_note(model_id)` returns the parked wording from Global Constraints when parked.

- [ ] **Step 1: Write failing tests** (fake adapter with `supports_sleep=True`, `sleep_ram_gb=26`, async `sleep`/`wake_up` recording calls, `process_alive`, `unload` recording; monkeypatch `psutil.virtual_memory` to control `available`):
  - `test_yield_parks_sleep_capable_model`: idle model, RAM available 60 GiB → `yield_model` True, adapter.sleep called once, unload not called, id in `parked_model_ids()`, not in `_models`.
  - `test_parked_model_is_not_loaded`: after park, `is_loaded` False, `get_adapter` None, `loaded_model_ids()` excludes it, `held_gb(card)` excludes it, `idle_models_on(card)` excludes it.
  - `test_yield_kills_when_ram_is_short`: available 30 GiB (< 26+16) → unload called, not parked.
  - `test_yield_kills_when_sleep_fails`: sleep raises → unload called, not parked, `yield_model` still True.
  - `test_yield_kills_when_parking_disabled`: `NOUS_GPU_PARK_SECONDS=0` → unload, not parked.
  - `test_load_wakes_parked_model`: park, then `load_model` → wake_up called, unload not called, model back in `_models` with fresh `loaded_at`, `_yields` cleared, not parked; `room_for_load` still entered (monkeypatch it to record).
  - `test_wake_failure_falls_back_to_cold_load`: wake raises → old adapter.unload called before the new adapter's `load`; model loaded via adapter_factory; not parked.
  - `test_dead_parked_process_is_cold_loaded`: `process_alive()` False → wake not called, old unload called, cold load happens.
  - `test_cancelled_wake_kills_and_forgets`: wake blocks on an event; cancel the `load_model` task → `CancelledError` propagates, old adapter unloaded, model in neither `_parked` nor `_models`.
  - `test_unload_model_kills_parked`: `unload_model(mid)` on a parked model → True, unload called, no longer parked.
  - `test_park_expiry`: parked_at older than `NOUS_GPU_PARK_SECONDS` → `check_idle_models()` kills it; younger → kept.
  - `test_low_ram_kills_oldest_parked`: two parked, available below 16 GiB → `check_idle_models()` kills the older first, re-checks RAM, stops when above.
  - `test_check_idle_drops_dead_parked`: `process_alive()` False → killed/forgotten by `check_idle_models()`.
  - `test_yield_note_for_parked`: note starts with `已休眠:` and ends with `,再次加载约几秒`; after discard the note is the plain `<reason> · HH:MM`.
- [ ] **Step 2: Run** `uv run pytest tests/test_model_manager_park.py -q` → FAIL.
- [ ] **Step 3: Implement.**
  - `yield_model`: after the idle re-check, if `adapter.supports_sleep`, `park_seconds() > 0`, and `psutil.virtual_memory().available >= (sleep_ram_gb + park_min_free_ram_gb()) * 1024**3`: `await adapter.sleep()` (shielded like the unload thread; on cancel → kill and forget, re-raise); success → move entry to `_parked`, record `_yields`, return True; any exception → warning, fall through to the existing kill path.
  - `load_model`: under the model lock, if `model_id in _parked`, run inside the same `room_for_load(...)` block: pop the parked record; if `process_alive()` → `await adapter.wake_up()` (on cancel/exception: kill in thread, log, and for exceptions continue to `_place_and_load`; cancel re-raises after the kill) → on success re-register `LoadedModel(spec, adapter, gpu_index, gpu_indices)`, clear `_load_failures`/`_yields`, log `唤醒 %r 用时 %.1fs`, return. Not alive → kill, then `_place_and_load`.
  - `unload_model`: if not in `_models` but parked → discard and return True.
  - `check_idle_models`: after TTL handling, discard parked that are expired or dead; then while available RAM < floor and anything parked, discard the oldest.
  - `yield_note`: parked wording.
- [ ] **Step 4: Run** new tests + `tests/test_model_manager_yield.py tests/test_gpu_yield*.py` → PASS.
- [ ] **Step 5: Commit** `Park a yielded vLLM model asleep and wake it on the next load`.

### Task 3: Wire-up, docs

**Files:**
- Modify: `backend/src/services/gpu_yield.py` (`room_for_load`)
- Modify: `backend/src/api/main.py` (shutdown loop ~line 878)
- Modify: `backend/src/api/routes/engines.py` (PATCH `/launch-params`, `/vram-budget`, `/gpu`)
- Modify: `CLAUDE.md` (GPU 1 双向让位 paragraph), `docs/wemm-video.md`
- Test: `backend/tests/test_gpu_yield_park.py` (new), extend an existing engines-route test file for the PATCH case

**Interfaces:** Consumes Task 2's `discard_parked`, `discard_parked_on`, `parked_model_ids`.

- [ ] **Step 1: Write failing tests:**
  - `test_room_for_load_discards_parked_when_still_short`: in the existing `room_for_load` test env (see `tests/test_gpu_yield_load.py` fixture), free stays short after yielding idle models; one parked model on the card → `discard_parked_on(card)` called, free re-measured, load proceeds when it now fits. Parked model that is the one being loaded must not be discarded.
  - `test_shutdown_kills_parked`: lifespan shutdown path calls `discard_parked` for each parked id (follow how existing shutdown tests drive it; if none exist, test a small extracted helper `_shutdown_models(mm)` in main.py).
  - `test_config_patch_discards_parked`: each of the three PATCH routes on a parked model calls `discard_parked(name)` (fake manager) after the write succeeds.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** In `room_for_load`, after the idle-yield loop and before the shortfall error: if still `free < need_gb`, `await manager.discard_parked_on(card)` excluding `model_id`, re-measure with `_free_gb`. Shutdown: after force-unloading loaded ids, discard all parked. PATCH routes: after the DB write, `await manager.discard_parked(name)` when a manager is present. Docs: CLAUDE.md — add one sentence to the GPU 1 paragraph (WeMM-Video 让位时休眠,唤醒约 2 秒,内存约 25 GiB,规则见 spec);`docs/wemm-video.md` — a short 「让位与休眠」 section for operators (what they see in the engine list, the two env vars).
- [ ] **Step 4: Run** full suite `-n 8` → only the two known macOS failures.
- [ ] **Step 5: Commit** `Free parked models when a load is still short, on shutdown and on config changes`.
