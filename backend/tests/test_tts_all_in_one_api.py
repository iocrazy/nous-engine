"""音色库接口 + nous-tts-all-in-one 服务从创建到出音频的整条路(模型用替身,不碰 GPU)。"""
from __future__ import annotations

import asyncio
import io
import wave

import pytest

from src.models.database import get_session_factory
from src.services import tts_comfy, tts_suite, tts_suite_service
from src.services import workflow_executor as we
from src.services.comfy.client import ComfyError
from src.services.inference.tts_fish import FishSpeechError
from src.services.nodes import tts_suite as node

SERVICE = "/v1/services/nous-tts-all-in-one"
FAKE_URL = "/files/images/2026-12-17/" + "a" * 32 + ".wav?token=t&expires=1"


def wav(seconds: float = 1.0, rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(rate * seconds))
    return buf.getvalue()


class FakeAdapter:
    is_loaded = True

    def __init__(self, answer: bytes | Exception):
        self.answer, self.payloads = answer, []

    async def speak(self, payload: dict) -> bytes:
        self.payloads.append(payload)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class FakeManager:
    def __init__(self, adapter):
        self.adapter, self.in_use = adapter, 0

    def get_adapter(self, model_id):
        return self.adapter if model_id == tts_suite.DRAMA3 else None

    def mark_adapter_in_use(self, adapter):
        self.in_use += 1

    def release_adapter(self, adapter):
        self.in_use -= 1


@pytest.fixture
def drama3(monkeypatch):
    """装一个「已加载」的 Drama 3 替身;产物落盘换成固定 URL。"""
    manager = FakeManager(FakeAdapter(wav(2.0)))
    monkeypatch.setattr(we, "_model_manager", manager)
    monkeypatch.setattr(node, "_write_media_sync", lambda data, **kw: {"url": FAKE_URL})
    return manager


async def _new_voice(client, name: str, clips: int = 1) -> dict:
    r = await client.post("/api/v1/voice-library", json={"name": name, "description": "测试"})
    assert r.status_code == 201, r.text
    voice = r.json()
    for i in range(clips):
        r = await client.post(
            f"/api/v1/voice-library/{voice['id']}/clips", data={"text": f"第{i}段。"},
            files={"file": (f"c{i}.wav", wav(1.0), "audio/wav")})
        assert r.status_code == 201, r.text
    return voice


async def _run(client, inputs: dict) -> dict:
    r = await client.post(f"{SERVICE}/predictions", json={"input": inputs})
    assert r.status_code == 200, r.text
    return r.json()


# ---------- 音色库 ----------

async def test_a_voice_keeps_its_clips_and_serves_them_back(client):
    voice = await _new_voice(client, "主播", clips=2)
    listed = (await client.get("/api/v1/voice-library")).json()
    assert [v["name"] for v in listed] == ["主播"]
    clips = listed[0]["clips"]
    assert [c["text"] for c in clips] == ["第0段。", "第1段。"]
    assert clips[0]["seconds"] == pytest.approx(1.0) and clips[0]["mime"] == "audio/wav"
    assert "audio" not in clips[0]
    r = await client.get(f"/api/v1/voice-library/{voice['id']}/clips/{clips[0]['id']}/audio")
    assert r.status_code == 200 and r.content == wav(1.0)
    assert r.headers["content-type"] == "audio/wav"


async def test_voice_names_are_unique_and_comma_free(client):
    await _new_voice(client, "主播", clips=0)
    assert (await client.post("/api/v1/voice-library", json={"name": "主播"})).status_code == 409
    assert (await client.post("/api/v1/voice-library", json={"name": "甲,乙"})).status_code == 422
    assert (await client.post("/api/v1/voice-library", json={"name": "  "})).status_code == 422
    other = await _new_voice(client, "旁白", clips=0)
    r = await client.patch(f"/api/v1/voice-library/{other['id']}", json={"name": "主播"})
    assert r.status_code == 409


@pytest.mark.parametrize("filename, data, text, message", [
    ("a.txt", b"x", "稿", "只收"),
    ("a.wav", b"", "稿", "空文件"),
    ("a.wav", b"not a wav", "稿", "读不出来"),
    ("a.wav", None, "   ", "逐字稿"),
    ("a.wav", "long", "稿", "最长"),
])
async def test_bad_clips_are_refused(client, filename, data, text, message):
    voice = await _new_voice(client, "主播", clips=0)
    body = wav(1.0) if data is None else wav(61.0, rate=8000) if data == "long" else data
    r = await client.post(f"/api/v1/voice-library/{voice['id']}/clips", data={"text": text},
                          files={"file": (filename, body, "application/octet-stream")})
    assert r.status_code == 422 and message in r.text, r.text


async def test_a_voice_holds_at_most_four_clips(client):
    voice = await _new_voice(client, "主播", clips=4)
    r = await client.post(f"/api/v1/voice-library/{voice['id']}/clips", data={"text": "稿"},
                          files={"file": ("c.wav", wav(1.0), "audio/wav")})
    assert r.status_code == 422 and "最多 4 段" in r.text


async def test_deleting_a_voice_removes_its_clips(client):
    voice = await _new_voice(client, "主播", clips=2)
    clip_id = (await client.get("/api/v1/voice-library")).json()[0]["clips"][0]["id"]
    assert (await client.delete(
        f"/api/v1/voice-library/{voice['id']}/clips/{clip_id}")).status_code == 204
    assert len((await client.get("/api/v1/voice-library")).json()[0]["clips"]) == 1
    assert (await client.delete(f"/api/v1/voice-library/{voice['id']}")).status_code == 204
    assert (await client.get("/api/v1/voice-library")).json() == []
    assert (await client.delete(f"/api/v1/voice-library/{voice['id']}")).status_code == 404


async def test_callers_see_only_usable_voices_and_never_the_audio(api_client, bearer_headers):
    await _new_voice(api_client, "主播", clips=1)
    await _new_voice(api_client, "空的", clips=0)
    r = await api_client.get("/v1/voices", headers=bearer_headers)
    assert r.status_code == 200, r.text
    assert r.json()["data"] == [
        {"name": "主播", "description": "测试", "tags": [], "clips": 1}]
    assert (await api_client.get("/v1/voices")).status_code == 400  # 没带 key


# ---------- 服务 ----------

async def test_creating_the_service_is_idempotent(client):
    first = (await client.put("/api/v1/tts-all-in-one/service")).json()
    again = (await client.put("/api/v1/tts-all-in-one/service")).json()
    assert first["created"] is True and again["created"] is False
    assert (first["name"], first["version"]) == ("nous-tts-all-in-one", 1)
    assert (again["id"], again["version"]) == (first["id"], 1)
    assert first["models"] == {"fishaudio_drama3": ["read", "clone", "dialog"]}
    schema = (await client.get(f"{SERVICE}/schema")).json()
    assert (schema["category"], schema["source_type"]) == ("app", "builtin")
    assert schema["input_schema"]["properties"]["mode"]["enum"] == ["read", "clone", "dialog"]


async def test_startup_sync_refreshes_a_stale_contract_but_never_creates(client):
    async with get_session_factory()() as session:
        assert await tts_suite_service.sync_if_present(session) is False
    await client.put("/api/v1/tts-all-in-one/service")
    async with get_session_factory()() as session:
        svc = await tts_suite_service._find(session)
        svc.exposed_inputs = [{"key": "old"}]
        await session.commit()
    async with get_session_factory()() as session:
        assert await tts_suite_service.sync_if_present(session) is True
        assert await tts_suite_service.sync_if_present(session) is False
        svc = await tts_suite_service._find(session)
        assert svc.exposed_inputs == tts_suite.exposed_inputs() and svc.version == 2


async def test_read_mode_returns_an_audio_url_and_its_length(client, drama3):
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "read", "text": "你好。", "seed": 3})
    assert done["status"] == "succeeded", done
    out = done["output"]["outputs"]["tts"]
    assert out["audio_url"] == FAKE_URL and out["items"] == [{"url": FAKE_URL, "kind": "audio"}]
    assert (out["duration_seconds"], out["sample_rate"], out["chars"]) == (2.0, 44100, 3)
    assert drama3.adapter.payloads == [{"text": "你好。", "format": "wav", "seed": 3}]
    assert drama3.in_use == 0


async def test_dialog_mode_sends_library_voices_per_speaker(client, drama3):
    await client.put("/api/v1/tts-all-in-one/service")
    await _new_voice(client, "甲", clips=2)
    await _new_voice(client, "乙", clips=1)
    done = await _run(client, {"mode": "dialog", "voices": "甲,乙",
                               "text": "<|speaker:0|>一<|speaker:1|>二"})
    assert done["status"] == "succeeded", done
    refs = drama3.adapter.payloads[0]["references"]
    assert [(r["speaker"], r["text"]) for r in refs] == [
        (0, "第0段。"), (0, "第1段。"), (1, "第0段。")]


async def test_an_unknown_voice_fails_the_task_with_its_name(client, drama3):
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "clone", "text": "a", "voice": "没这个"})
    assert done["status"] == "failed" and "没这个" in done["error"]
    assert drama3.adapter.payloads == []


async def test_an_unloaded_model_fails_fast_instead_of_loading(client, monkeypatch):
    class Unloaded(FakeManager):
        def get_adapter(self, model_id):
            return None

        async def get_loaded_adapter(self, model_id):  # 走到这里 = 在请求路径上加载了模型
            raise AssertionError("the service must not load models")

    async def no_node(class_types):
        return dict.fromkeys(class_types)

    monkeypatch.setattr(we, "_model_manager", Unloaded(None))
    monkeypatch.setattr(node, "get_node_infos", no_node)
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "read", "text": "a"})
    assert done["status"] == "failed" and "model_not_ready" in done["error"]


NODE_INFO = {"input": {"required": {
    "text": ["STRING", {"multiline": True, "default": ""}],
    "seed": ["INT", {"default": 0, "min": 0, "max": 2**31 - 1}],
    "temperature": ["FLOAT", {"default": 0.7}], "top_p": ["FLOAT", {"default": 0.7}],
    "top_k": ["INT", {"default": 30}], "max_new_tokens": ["INT", {"default": 0}],
    "single_chunk": ["BOOLEAN", {"default": False}]}}}


class FakeComfy:
    """ComfyUI 的替身:记下上传与提交的图,`history` 是它对这张图的回答。"""

    def __init__(self, history: dict | None = None):
        self.uploads, self.graphs, self.downloads = [], [], []
        self.history = history or {"status": {"status_str": "success", "completed": True}, "outputs": {
            "1": {"audio": [{"filename": "nous_drama3_ab.wav", "subfolder": "", "type": "temp"}]}}}

    async def upload_image(self, filename, content, mime="image/png"):
        self.uploads.append((filename, content, mime))
        return filename

    async def submit(self, graph):
        self.graphs.append(graph)
        return "prompt-1"

    async def wait(self, prompt_id, *, timeout_s, should_abort=None):
        return self.history

    async def download(self, item):
        self.downloads.append(item)
        return wav(3.0)


@pytest.fixture
def comfy_hosted(monkeypatch):
    """引擎里没加载 Drama 3,ComfyUI 里装了它的节点。"""
    async def has_node(class_types):
        return dict.fromkeys(class_types, NODE_INFO)

    fake = FakeComfy()
    monkeypatch.setattr(we, "_model_manager", FakeManager(None))
    monkeypatch.setattr(node, "get_node_infos", has_node)
    monkeypatch.setattr(node, "get_comfy_client", lambda: fake)
    monkeypatch.setattr(node, "_write_media_sync", lambda data, **kw: {"url": FAKE_URL})
    return fake


async def test_without_the_engine_copy_the_request_goes_through_comfyui(client, comfy_hosted):
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "read", "text": "你好", "seed": 7, "top_k": 5})
    assert done["status"] == "succeeded", done
    inputs = comfy_hosted.graphs[0]["1"]["inputs"]
    assert comfy_hosted.graphs[0]["1"]["class_type"] == "NousDrama3Speak"
    # 给了的用请求的,没给的用节点自己报的默认值。
    assert inputs == {"text": "你好", "seed": 7, "top_k": 5, "temperature": 0.7, "top_p": 0.7,
                      "max_new_tokens": 0, "single_chunk": False}
    assert comfy_hosted.downloads == [{"filename": "nous_drama3_ab.wav", "subfolder": "", "type": "temp"}]
    out = done["output"]["outputs"]["tts"]
    assert out["backend"] == "comfyui" and out["duration_seconds"] == pytest.approx(3.0)
    assert out["audio_url"] == FAKE_URL and out["items"] == [{"url": FAKE_URL, "kind": "audio"}]


async def test_comfyui_gets_library_clips_as_uploaded_files_per_speaker(client, comfy_hosted):
    await client.put("/api/v1/tts-all-in-one/service")
    await _new_voice(client, "甲", clips=2)
    await _new_voice(client, "乙", clips=1)
    done = await _run(client, {"mode": "dialog", "voices": "甲,乙",
                               "text": "<|speaker:0|>一<|speaker:1|>二"})
    assert done["status"] == "succeeded", done
    import json
    refs = json.loads(comfy_hosted.graphs[0]["1"]["inputs"]["references"])
    assert [(r["speaker"], r["text"]) for r in refs] == [(0, "第0段。"), (0, "第1段。"), (1, "第0段。")]
    assert [r["file"] for r in refs] == [name for name, _, _ in comfy_hosted.uploads]
    # 三段内容相同 → 同一个文件名:参考音在 ComfyUI 的输入目录里不会越积越多。
    assert len({name for name, _, _ in comfy_hosted.uploads}) == 1
    assert all(name.startswith("nous_tts_") and "/" not in name for name, _, _ in comfy_hosted.uploads)


async def test_a_loaded_engine_copy_wins_over_comfyui(client, drama3, monkeypatch):
    async def never(class_types):
        raise AssertionError("ComfyUI must not be asked while the engine copy is loaded")

    monkeypatch.setattr(node, "get_node_infos", never)
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "read", "text": "a"})
    assert done["status"] == "succeeded" and done["output"]["outputs"]["tts"]["backend"] == "engine"


@pytest.mark.parametrize("history, needle", [
    ({"status": {"status_str": "error", "completed": False, "messages": [
        ["execution_error", {"node_id": "1", "node_type": "NousDrama3Speak",
                             "exception_message": "CUDA out of memory"}]]}, "outputs": {}},
     "CUDA out of memory"),
    ({"status": {"status_str": "success", "completed": True}, "outputs": {}}, "没有产出音频"),
])
async def test_a_comfyui_failure_fails_the_task_with_its_reason(client, comfy_hosted, history, needle):
    comfy_hosted.history = history
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "read", "text": "a"})
    assert done["status"] == "failed" and needle in done["error"], done


async def test_comfyui_rejecting_the_graph_fails_the_task(client, comfy_hosted, monkeypatch):
    async def refuse(graph):
        raise ComfyError("ComfyUI 拒绝了工作流", status_code=422)

    monkeypatch.setattr(comfy_hosted, "submit", refuse)
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "read", "text": "a"})
    assert done["status"] == "failed" and "拒绝了工作流" in done["error"]


def test_the_comfyui_graph_always_carries_a_seed_the_node_accepts():
    req = tts_suite.parse_request({"mode": "read", "text": "a"})
    seeds = {tts_comfy.build_graph(req, [], NODE_INFO)["1"]["inputs"]["seed"] for _ in range(4)}
    assert len(seeds) > 1 and all(0 <= s < 2**31 for s in seeds)   # 没给种子 → 每次抽一个
    big = tts_suite.parse_request({"mode": "read", "text": "a", "seed": 2**40 + 5})
    assert tts_comfy.build_graph(big, [], NODE_INFO)["1"]["inputs"]["seed"] == 5
    assert "references" not in tts_comfy.build_graph(req, [], NODE_INFO)["1"]["inputs"]


async def test_a_server_error_fails_the_task_and_releases_the_model(client, monkeypatch):
    manager = FakeManager(FakeAdapter(FishSpeechError(500, "boom")))
    monkeypatch.setattr(we, "_model_manager", manager)
    await client.put("/api/v1/tts-all-in-one/service")
    done = await _run(client, {"mode": "read", "text": "a"})
    assert done["status"] == "failed" and "boom" in done["error"]
    assert manager.in_use == 0


async def test_invalid_input_is_refused_before_a_task_is_queued(client, drama3):
    await client.put("/api/v1/tts-all-in-one/service")
    r = await client.post(f"{SERVICE}/predictions", json={"input": {"mode": "edit", "text": "a"}})
    assert r.status_code == 422 and "mode" in r.text
    r = await client.post(f"{SERVICE}/predictions", json={"input": {"mode": "read"}})
    assert r.status_code == 422 and "text" in r.text


async def test_requests_reach_the_model_one_at_a_time(client, drama3):
    running = peak = 0

    async def slow(payload):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return wav(1.0)

    drama3.adapter.speak = slow
    await client.put("/api/v1/tts-all-in-one/service")
    results = await asyncio.gather(*[_run(client, {"mode": "read", "text": f"第{i}句"})
                                     for i in range(3)])
    assert [r["status"] for r in results] == ["succeeded"] * 3 and peak == 1


@pytest.mark.parametrize("installed", [True, False])
async def test_the_admin_can_see_whether_comfyui_can_take_requests(client, monkeypatch, installed):
    from src.api.routes import tts_suite as route

    async def infos(class_types):
        return dict.fromkeys(class_types, NODE_INFO if installed else None)

    monkeypatch.setattr(route, "get_node_infos", infos)
    r = await client.get("/api/v1/tts-all-in-one/backends")
    assert r.status_code == 200 and r.json() == {"comfyui": {"fishaudio_drama3": installed}}
