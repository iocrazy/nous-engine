# Shot-boundary service (TransNetV2 on GPU) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Serve TransNetV2 shot-boundary probabilities from nous-engine on a GPU, behind `POST /v1/shot-boundaries`, so nous-app stops running the model on CPU.

**Architecture:** Same shape as MOSS ASR (`asr_sglang.SGLangOmniAdapter`): a ModelManager-managed adapter spawns a small HTTP subprocess (backend venv, torch already there), the public route authenticates, resolves the service to the subprocess's loopback `base_url`, and forwards the raw frames. The model definition is vendored (MIT, trimmed to the network itself); weights live in the model root.

**Tech Stack:** FastAPI, torch 2.13 (inference extra, production only), httpx, pytest. CI installs NO extras, so nothing imported at test collection may import torch.

**Spec:** nous-app worktree `feature/transnet-shot-cut`: `docs/superpowers/specs/2026-12-17-shot-boundary-on-engine-design.md` (§3, §5, §6).

## Global Constraints

- Tests never spawn the real server or touch a GPU: mock `subprocess.Popen`; add the server's module name to conftest's `_INFERENCE_SERVER_MARKERS`.
- Data plane is read-only for placement: not loaded → 503 `model_not_ready`, never load in the request path.
- Service names start with `nous-`; the published name is `nous-transnetv2`.
- Frame format is fixed: 48×27 RGB24, 3888 bytes a frame, concatenated. Window 100, stride 50, keep indices 25..74 of each window, pad the start with 25 copies of the first frame and the end with copies of the last frame up to a full window.
- Model type / service category string: `shot_boundary`.
- No `runs-on: self-hosted` + `pull_request` workflow changes.
- fp32 only (autocast changes outputs; not validated).

## Review Focus

- A body whose length is not `frames × 3888`, or zero frames → 400 with a code, never a 500 and never an empty 200.
- Subprocess died after load (adapter says loaded, port dead) → 503 with a code, not a hung request.
- Upstream returns a different number of values than frames sent → 502, not passed through.
- A second request while one is running → serialized, both succeed (fixed VRAM).
- Weights file missing or wrong sha at subprocess start → load fails with the reason in the log tail; the engine stays up.

---

### Task 1: Windowing core (no torch at import)

**Files:** Create `backend/src/services/shot_boundary/__init__.py`, `backend/src/services/shot_boundary/windows.py`; Test `backend/tests/test_shot_boundary_windows.py`.

**Interfaces — Produces:**
- `FRAME_W, FRAME_H, FRAME_BYTES = 48, 27, 3888`; `WINDOW, STEP, PAD = 100, 50, 25`
- `window_starts(n: int) -> list[int]` — padded-index starts of each window.
- `padded_window(frames: np.ndarray, start: int) -> np.ndarray` — `uint8[100,27,48,3]` for a window, with the padding rule above, without materialising the whole padded video.
- `probabilities(frames: np.ndarray, run_window: Callable[[np.ndarray], np.ndarray]) -> np.ndarray` — `float32[n]`; `run_window` maps `uint8[100,27,48,3]` → `float32[100]`. Raises `ValueError` on wrong shape/dtype or `n == 0`.

- [ ] Tests (numpy only): shapes for n in (1, 7, 50, 99, 100, 101, 250, 3000); with `run_window = lambda w: w[:, 0, 0, 0] / 255` and frames whose pixel value is `i % 256`, the output equals `(i % 256)/255` for every i (proves alignment and that each frame is taken from exactly one window); padding uses first/last frame; bad shape, bad dtype, zero frames raise.
- [ ] Implement; run; commit.

### Task 2: Vendored model + server subprocess

**Files:** Create `backend/src/services/shot_boundary/transnetv2.py` (the network only: `TransNetV2`, `StackedDDCNNV2`, `DilatedDCNNV2`, `Conv3DConfigurable`, `FrameSimilarity`, `ColorHistograms`; header with source repo, version 1.0.5, MIT notice), `backend/src/services/shot_boundary/server.py`, `backend/THIRD_PARTY_NOTICES` entry or the repo's existing equivalent; Test `backend/tests/test_shot_boundary_server.py`; Manual `backend/tests/manual/verify_shot_boundary.py`.

**Interfaces — Produces (server, loopback only):**
- `python -m src.services.shot_boundary.server --weights <file> --sha256 <hex> --host 127.0.0.1 --port <n>`
- `GET /health` → 200 `{"status":"ok"}` once the model is on the device.
- `POST /v1/probabilities`, header `X-Frame-Count: <n>`, body raw frames → 200 `application/octet-stream`, `n` little-endian float32; header `X-Frame-Count: <n>`. 400 JSON `{"error":{"code": "bad_frame_count" | "bad_body_length" | "too_many_frames"}}`. One inference at a time (`asyncio.Lock`), run in a thread.
- `build_app(run_window, *, max_frames: int) -> FastAPI` so tests inject a fake `run_window` (no torch).
- Weights sha mismatch / missing file → exit code 2 with one line on stderr.

- [ ] Tests (no torch): `build_app` with a fake `run_window`: happy path round-trips n values; header/body mismatch codes; too many frames; two concurrent requests both succeed and never overlap (fake records overlap).
- [ ] Implement server; vendor the model (`torch` imported only inside `server.main()` / `transnetv2.py`).
- [ ] Manual parity (Mac scratch env, torch + transnetv2-pytorch): vendored net with the package's weights vs the package on 300 random frames and on 60 red + 60 blue frames: max abs diff < 1e-5; red/blue: only frame 59 > 0.5. Record the numbers in the commit message.
- [ ] Commit.

### Task 3: Adapter

**Files:** Create `backend/src/services/inference/shot_boundary.py`; Modify `backend/tests/conftest.py` (`_INFERENCE_SERVER_MARKERS` += `"shot_boundary.server"`); Test `backend/tests/test_shot_boundary_adapter.py` (mirror `test_asr_sglang_adapter.py`).

**Interfaces — Produces:** `ShotBoundaryAdapter(InferenceAdapter)` with the ModelManager contract of `SGLangOmniAdapter` (`load`, `unload`, `base_url`, `_port`, `pid`, `is_loaded`, `_health_check`, `infer` raises `NotImplementedError`); kwargs `gpu_uuid` (required — no default card baked in), `weights_file="transnetv2-pytorch-weights.pth"`, `sha256` (required), `max_frames=200_000`, `startup_timeout=120`, `kill_timeout=15`. Env: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<uuid>`, `NO_PROXY` loopback. argv uses `sys.executable -m src.services.shot_boundary.server`, cwd = backend dir. `estimated_vram_mb` = measured value (Task 7), placeholder 1024 until then. `safe_killpg` on unload.

- [ ] Tests: argv/env built as specified; missing `gpu_uuid` or `sha256` → `ValueError` at construction; load polls health then marks loaded; child exits early → `RuntimeError` carrying the stdout tail and the process is reaped; unload kills the group; guard test: a real Popen of this argv is blocked by conftest.
- [ ] Implement; run; commit.

### Task 4: Model definition + type registration

**Files:** Create `backend/configs/models.d/transnetv2.yaml`; Modify `backend/src/config.py` (`recommend_vram_budget_gb`: `shot_boundary` with the ×1.25 group), `backend/src/services/workflow_snapshot.py` (`_METER_DIM_BY_CATEGORY["shot_boundary"] = "calls"`), `backend/src/services/status_sampler.py` only if an unknown type breaks it (read first); Tests: existing `test_resident_capacity.py`, `test_moss_asr_gpu_uuid_consistency.py`-style check that the yaml's `gpu` index and `gpu_uuid` name the same card (reuse that test's helper).

yaml: `adapter: src.services.inference.shot_boundary.ShotBoundaryAdapter`, `id: transnetv2`, `type: shot_boundary`, `paths.main: vision/TransNetV2`, `gpu: 0`, `resident: true`, `vram_mb: <measured>`, `params: {gpu_uuid: GPU-f4334111-b8d2-4df3-ea0f-6177698f8ce9, sha256: <weights sha>}`. If the resident budget on GPU 0 does not fit the measured value → `resident: false` + `ttl_seconds: 3600` and record a Ruling (nous-app then sees `model_not_ready` until someone loads it — report to the user).

- [ ] Run the scanner/registry/capacity tests; commit.

### Task 5: Public route

**Files:** Create `backend/src/api/routes/shot_boundaries.py`; Modify `backend/src/api/main.py` (include router), `backend/tests/test_data_plane_readonly.py` (add the module); Test `backend/tests/test_shot_boundaries_endpoint.py` (mirror `test_rerank_endpoint.py`: fake upstream via patched `httpx.AsyncClient.post` on a `test-sb.invalid` base_url).

**Interfaces — Produces:** `POST /v1/shot-boundaries?model=<service>&frames=<n>`, body `application/octet-stream` raw frames. Auth `auth_bearer_or_admin_session`; `resolve_service_for_call`; category must be `shot_boundary` else 400 `not_a_shot_boundary_model`; `preflight_quota`; endpoint via `resolve_chat_endpoint` (503 `model_not_ready` when not loaded). Body is read with a hard cap of `frames × 3888` (+0) bytes — more or fewer → 400 `bad_body_length`; `frames < 1` → 400 `bad_frame_count`; `frames > 200_000` → 413 `too_many_frames`. Forward to `{base_url}/v1/probabilities`, timeout `max(30, frames / 500)` s, `trust_env=False`. Upstream unreachable/timeout → 503 `shot_boundary_unavailable`; upstream non-200 → 502 `shot_boundary_failed` (detail carries upstream status + code); value count ≠ frames → 502 `bad_upstream_response`. Response 200 JSON `{"model": <service>, "frames": n, "probabilities": [float × n]}` (rounded to 4 decimals). Usage: one call recorded against the key (same helper the non-LLM routes use — read `audio.py`/`openai_compat` ASR path and reuse; if none fits without LLM tokens, skip metering and note it in docs).

- [ ] Tests: happy path (values, model echoed, upstream got the exact bytes and `X-Frame-Count`); each error row above; wrong category; inactive service; key without grant → 403/404 as rerank; not loaded → 503 `model_not_ready`.
- [ ] Implement; run the full suite `uv run pytest tests -n 8`; commit.

### Task 6: Frontend category + docs

**Files:** Modify `frontend/src/api/services.ts` (+test), `frontend/src/api/keys.ts` (+test), `frontend/src/components/overlays/ModelsOverlay.tsx`, `frontend/src/pages/ServicesList.tsx`, `frontend/src/pages/ServiceDetail.tsx` only if it switches on category for the playground (no playground for this type); Create `docs/shot-boundary.md`; Modify `CLAUDE.md` (short section after 重排).

- [ ] `ServiceCategory` += `'shot_boundary'`; endpoint hint `POST /v1/shot-boundaries`; type label `镜头边界`; counts map. `npm run lint && npm test && npx tsc -b`.
- [ ] Docs: request/response, error codes, frame format, the windowing rule, speed measured, how to verify on the box.
- [ ] Commit.

### Task 7: Ship and verify on the real stack (needs the user's go-ahead for push/merge)

- [ ] Put the weights at `<MODELS_ROOT>/nous/vision/TransNetV2/transnetv2-pytorch-weights.pth` on gpupc (download the wheel from the PyPI mirror there, extract the one file, verify sha256). Ask the user before writing to the model root.
- [ ] Push branch, open PR, CI green, merge (user), autodeploy; if the autodeploy guard refuses (ComfyUI rendering), wait and retry.
- [ ] On the box: `enginectl status`; model `transnetv2` loaded; measure its VRAM with `nvidia-smi --query-compute-apps` and correct `vram_mb` / `estimated_vram_mb` in a follow-up if off by > 20%.
- [ ] Publish service `nous-transnetv2` (register-model) and grant it to nous-app's key (admin API; ask the user which key if more than one).
- [ ] `tests/manual/verify_shot_boundary.py` against the live endpoint: red/blue frames → only frame 59 > 0.5; 17.5k random frames timing.
