from copy import deepcopy

import pytest

from src.api.routes.comfy_templates import sync_one
from src.models.comfy_template import ComfySync
from src.services.comfy import workflow_sync

KIND = "PrimitiveStringMultiline"
API = "/api/v1/comfy-templates"
FIELD = "448.value"
WF = {
    "448": {"class_type": KIND, "inputs": {"value": "published"}},
    "564": {"class_type": KIND, "inputs": {"value": "default"}},
    "22": {"class_type": "SaveImage", "inputs": {"images": ["448", 0]}},
}


def text_node(node_id, value):
    return {"type": KIND, "id": node_id, "inputs": [{"name": "value", "widget": {"name": "value"}}],
            "widgets_values": [value]}


@pytest.fixture
async def saved(client, monkeypatch):
    canvas = {"nodes": [text_node(448, "old disk"), text_node(564, "test prompt")], "links": []}

    async def read(path=None):
        return canvas if path else ["MOSS/example.json"]

    monkeypatch.setattr(workflow_sync, "read_saved", read)
    tid = (await client.post(API, json={"name": "nous-sync", "workflow": WF})).json()["id"]
    url = f"{API}/{tid}"
    mapping = {"exposed_params": [{"key": "prompt", "label": "prompt", "type": "string",
                                   "comfy_node_id": "564", "comfy_input": "value"}]}
    assert (await client.put(url + "/mapping", json=mapping)).status_code == 200
    revision = (await client.get(url)).json()["revision"]
    payload = {"action": "preview", "revision": revision, "path": "MOSS/example.json"}
    result = (await client.post(url + "/sync", json=payload)).json()
    assert list(result["fields"]) == [FIELD]
    return url, canvas, {**payload, "digest": result["digest"], "fields": [FIELD], "automatic": True}


async def poll(session, url):
    tid = int(url.split("/")[-1])
    session.expire_all()
    binding = (await session.get(ComfySync, tid)).binding
    await session.rollback()
    await sync_one(session, tid, binding)


@pytest.mark.asyncio
async def test_bind_then_save_and_undo(saved, client, db_session):
    url, canvas, body = saved
    sync = url + "/sync"
    assert (await client.get(sync + "/files")).json() == ["MOSS/example.json"]
    assert (await client.post(sync, json={**body, "action": "bind"})).status_code == 200
    canvas["nodes"][1]["widgets_values"][0] = "another test"
    await poll(db_session, url)
    assert (await client.get(url)).json()["workflow_json"] == WF
    canvas["nodes"][0]["widgets_values"][0] = "updated rule"
    await poll(db_session, url)
    expected = deepcopy(WF)
    expected["448"]["inputs"]["value"] = "updated rule"
    assert (await client.get(url)).json()["workflow_json"] == expected
    state = (await client.get(sync)).json()
    assert state["automatic"] and len(state["history"]) == 1
    assert (await client.post(sync, json={"action": "undo", "revision": state["revision"]})).status_code == 200
    await poll(db_session, url)
    assert (await client.get(url)).json()["workflow_json"] == WF
    assert not (await client.get(sync)).json()["automatic"]


@pytest.mark.asyncio
async def test_protect_schema_and_stale_preview(saved, client, db_session):
    url, canvas, body = saved
    sync = url + "/sync"
    body["action"] = "apply"
    for key in ["564.value", "448.seed", "392.api_token"]:
        assert (await client.post(sync, json={**body, "fields": [key]})).status_code == 422
    assert (await client.post(sync, json={**body, "digest": "changed"})).status_code == 409
    assert (await client.post(sync, json=body)).status_code == 200
    assert (await client.post(sync, json=body)).status_code == 409
    before = (await client.get(url)).json()
    assert before["workflow_json"]["448"]["inputs"]["value"] == "old disk"
    canvas["nodes"][0]["widgets_values"][0] = "new"
    canvas["links"].append([1, 448, 0, 22, 0, "STRING"])
    await poll(db_session, url)
    assert (await client.get(url)).json() == before
    assert not (await client.get(sync)).json()["automatic"]
    assert (await client.post(sync, json={"action": "disconnect", "revision": before["revision"]})).is_success
    assert (await client.get(sync)).json()["path"] == ""


@pytest.mark.asyncio
async def test_mapping_change_stops_writer(saved, client, db_session):
    url, canvas, body = saved
    assert (await client.post(url + "/sync", json={**body, "action": "bind"})).is_success
    assert (await client.put(url + "/mapping", json={"exposed_params": []})).is_success
    canvas["nodes"][0]["widgets_values"][0] = "different"
    await poll(db_session, url)
    assert (await client.get(url)).json()["workflow_json"] == WF
    assert not (await client.get(url + "/sync")).json()["automatic"]


def test_ignore_linked_or_ambiguous_widgets():
    node = text_node(448, "value")
    node["inputs"][0]["link"] = 55
    assert not workflow_sync.inspect_canvas({"nodes": [node]}, WF, [])["fields"]
    node["inputs"][0]["link"] = None
    node["widgets_values"].append("extra")
    assert not workflow_sync.inspect_canvas({"nodes": [node]}, WF, [])["fields"]


@pytest.mark.parametrize("path", ["../private.json", "/abs.json", "%2e%2e/file.json", "x\\y.json", "file.txt"])
@pytest.mark.asyncio
async def test_invalid_path(path):
    with pytest.raises(ValueError):
        await workflow_sync.read_saved(path)


@pytest.mark.asyncio
async def test_block_retired_service_without_blocking_prompt(client, monkeypatch):
    kind = "SetGeneralLLMServiceConnector|Mie"
    model = {"class_type": kind, "inputs": {"model_select": "nous-active", "api_token": ""}}
    canvas = {"nodes": [text_node(448, "new"), {
        "id": 392, "type": kind, "inputs": [{"name": n, "widget": {"name": n}} for n in model["inputs"]],
        "widgets_values": ["nous-unavailable", "not-for-sync"],
    }]}

    async def read(path):
        return canvas

    monkeypatch.setattr(workflow_sync, "read_saved", read)
    response = await client.post(API, json={"name": "nous-model-sync", "workflow": {**WF, "392": model}})
    url = f"{API}/{response.json()['id']}"
    rev = (await client.get(url)).json()["revision"]
    body = {"action": "preview", "revision": rev, "path": "canvas.json"}
    proposal = (await client.post(url + "/sync", json=body)).json()
    assert proposal["fields"]["392.model_select"]["blocked"]
    assert "not-for-sync" not in str(proposal)
    body.update(action="apply", digest=proposal["digest"], fields=["392.model_select"])
    assert (await client.post(url + "/sync", json=body)).status_code == 422
    body["fields"] = [FIELD]
    assert (await client.post(url + "/sync", json=body)).is_success
    graph = (await client.get(url)).json()["workflow_json"]
    assert graph["392"] == model and graph["448"]["inputs"]["value"] == "new"
