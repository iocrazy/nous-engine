"""nous-tts-all-in-one 的纯逻辑:入参校验、翻成模型服务端请求体、服务契约。"""
from __future__ import annotations

import base64

import pytest

from src.services import tts_suite as ts
from src.services.service_schema import build_service_io_schema, validate_service_input

CLIP = ts.Reference(audio=b"RIFFxxxx", text="参考句。")
DATA_URI = "data:audio/wav;base64," + base64.b64encode(b"RIFFyyyy").decode()


def test_read_mode_needs_only_text():
    req = ts.parse_request({"text": "  你好。 "})
    assert (req.mode, req.model, req.text) == ("read", "fishaudio_drama3", "你好。")
    assert ts.build_fish_payload(req, {}) == {"text": "你好。", "format": "wav"}


def test_clone_mode_sends_every_clip_of_the_voice():
    req = ts.parse_request({"mode": "clone", "text": "你好", "voice": "主播"})
    payload = ts.build_fish_payload(req, {"主播": [CLIP, CLIP]})
    assert payload["references"] == [
        {"audio": base64.b64encode(b"RIFFxxxx").decode(), "text": "参考句。"}] * 2


def test_clone_mode_accepts_an_inline_reference_with_its_transcript():
    req = ts.parse_request({"mode": "clone", "text": "你好", "reference_audio": DATA_URI,
                            "reference_text": "稿"})
    assert ts.build_fish_payload(req, {})["references"] == [
        {"audio": base64.b64encode(b"RIFFyyyy").decode(), "text": "稿"}]


def test_dialog_mode_pins_each_voice_to_its_speaker_and_skips_blanks():
    req = ts.parse_request({"mode": "dialog", "voices": "甲, ,丙",
                            "text": "<|speaker:0|>一<|speaker:1|>二<|speaker:2|>三"})
    refs = ts.build_fish_payload(req, {"甲": [CLIP], "丙": [CLIP]})["references"]
    assert [r["speaker"] for r in refs] == [0, 2]


def test_dialog_mode_works_without_any_voice():
    req = ts.parse_request({"mode": "dialog", "text": "<|speaker:0|>一<|speaker:1|>二"})
    assert "references" not in ts.build_fish_payload(req, {})


@pytest.mark.parametrize("data, message", [
    ({"text": "   "}, "text"),
    ({"text": "x" * (ts.MAX_TEXT_CHARS + 1)}, "最多"),
    ({"text": "a", "mode": "edit"}, "mode"),
    ({"text": "a", "model": "cosyvoice2"}, "model"),
    ({"text": "a", "mode": "clone"}, "voice"),
    ({"text": "a", "mode": "clone", "voice": "甲", "reference_audio": DATA_URI}, "只能给一个"),
    ({"text": "a", "mode": "clone", "reference_audio": DATA_URI}, "逐字稿"),
    ({"text": "a", "mode": "clone", "reference_audio": "http://x/a.wav",
      "reference_text": "稿"}, "data URI"),
    ({"text": "a", "mode": "clone", "reference_text": "稿",
      "reference_audio": "data:image/png;base64,AAAA"}, "audio/"),
    ({"text": "没有角色标签", "mode": "dialog"}, "speaker"),
    ({"text": "<|speaker:16|>a", "mode": "dialog"}, "最大 15"),
    ({"text": "<|speaker:0|>a<|speaker:1|>b"}, "对白模式"),
    ({"text": "<|speaker:0|>a<|speaker:1|>b", "mode": "clone", "voice": "甲"}, "对白模式"),
    ({"text": "a", "temperature": 1.5}, "temperature"),
    ({"text": "a", "top_p": "0.5"}, "top_p"),
    ({"text": "a", "seed": -1}, "seed"),
    ({"text": "a", "seed": True}, "seed"),
])
def test_bad_requests_are_refused(data, message):
    with pytest.raises(ts.SuiteInputError, match=message):
        ts.parse_request(data)


def test_an_oversized_inline_reference_is_refused():
    big = "data:audio/wav;base64," + base64.b64encode(
        b"x" * (ts.MAX_INLINE_REFERENCE_BYTES + 1)).decode()
    with pytest.raises(ts.SuiteInputError, match="最大 10 MB"):
        ts.parse_request({"mode": "clone", "text": "a", "reference_audio": big,
                          "reference_text": "稿"})


def test_sampling_is_passed_through_only_when_given():
    req = ts.parse_request({"text": "a", "temperature": 0.5, "top_p": 1, "seed": 7})
    assert ts.build_fish_payload(req, {}) == {
        "text": "a", "format": "wav", "temperature": 0.5, "top_p": 1.0, "seed": 7}


def test_a_voice_that_is_missing_or_empty_is_named_in_the_error():
    req = ts.parse_request({"mode": "clone", "text": "a", "voice": "不存在"})
    with pytest.raises(ts.SuiteInputError, match="不存在"):
        ts.build_fish_payload(req, {})
    with pytest.raises(ts.SuiteInputError, match="还没有参考片段"):
        ts.build_fish_payload(req, {"不存在": []})


def test_every_listed_model_only_offers_known_modes():
    assert ts.DEFAULT_MODEL in ts.MODELS
    for modes in ts.MODELS.values():
        assert modes and set(modes) <= set(ts.MODES)


def test_the_contract_points_every_input_at_the_one_node():
    node_ids = {n["id"] for n in ts.snapshot()["nodes"]}
    assert node_ids == {ts.NODE_ID}
    for item in ts.exposed_inputs() + ts.exposed_outputs():
        assert item["node_id"] == ts.NODE_ID and item["input_name"] == item["key"]


def test_the_published_schema_requires_text_and_limits_mode_and_model():
    schema = build_service_io_schema(ts.exposed_inputs(), ts.exposed_outputs(), ts.snapshot())
    props = schema["input_schema"]["properties"]
    assert schema["input_schema"]["required"] == ["mode", "text"]
    assert props["mode"]["enum"] == list(ts.MODES)
    assert props["model"]["enum"] == list(ts.MODELS)
    assert props["voices"]["x-visible-when"] == {"mode": "dialog"}
    assert schema["output_schema"]["properties"]["audio_url"] == {
        "type": "string", "format": "uri", "description": "音频"}
    assert validate_service_input(schema["input_schema"], {"mode": "read", "text": "a"}) == []
    assert validate_service_input(schema["input_schema"], {"mode": "edit", "text": "a"})
    assert validate_service_input(schema["input_schema"], {"mode": "read"})
