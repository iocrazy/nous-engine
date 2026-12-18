import io
import json
import zipfile
from itertools import count
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.api.routes import training_datasets as routes
from src.models.training import TrainingRun, TrainingSample
from src.services import training_datasets as ds
from src.services import training_groups as g
from src.services import training_studio as studio

from .test_training_datasets import BASE, png
from .test_training_studio import run_worker, setup_trainer

_position = count()


def S(stem, slot, caption="", group_key=None):
    n = next(_position)
    return {"id": f"s{n}", "name": f"{stem}.png", "stem": stem, "slot": slot,
            "group_key": group_key, "caption": caption, "position": n}


def test_derive_key():
    assert [g.derive_key(s) for s in ("1_end", "1_start_1", "7", "a_b_c")] == ["1", "1", "7", "a"]


def test_build_groups_reports_every_problem():
    samples = [S("1_end", 0, caption="x"), S("1_start_1", 1), S("1_start_2", 2),
               S("2_end", 0, caption=""), S("2_start_1", 1), S("2_start_1b", 1),
               S("3_start_1", 1)]
    one, two, three = g.build_groups(samples, 2)
    assert one.problems == [] and len(one.inputs) == 2
    assert two.problems == ["输入 1 多于一张", "输入 2 缺少", "缺少描述"]
    assert three.problems == ["缺少输出", "输入 2 缺少"]
    assert g.trainable(one, allow_blank=False) and not g.trainable(two, allow_blank=True)


def test_manual_group_key_overrides_derived():
    samples = [S("x_end", 0, caption="c"), S("y_in", 1, group_key="x")]
    assert g.build_groups(samples, 1)[0].problems == []


def test_stem_without_underscore_pairs_with_input():
    samples = [S("7", 0, caption="c"), S("7_in", 1)]
    groups = g.build_groups(samples, 1)
    assert len(groups) == 1 and groups[0].problems == []


def test_duplicate_shows_earliest_and_blank_allowed():
    first, second = S("1_start_1", 1), S("1_start_1b", 1)
    out = S("1_end", 0, caption="  ")
    (group,) = g.build_groups([second, first, out], 1)
    assert group.inputs[0] is first
    assert group.problems == ["输入 1 多于一张", "缺少描述"]
    assert not g.trainable(group, allow_blank=True)
    (blank,) = g.build_groups([S("9_end", 0), S("9_in", 1)], 1)
    assert blank.problems == ["缺少描述"]
    assert g.trainable(blank, allow_blank=True) and not g.trainable(blank, allow_blank=False)


def test_groups_ordered_by_first_sample_and_extra_output():
    a, b, c = S("2_in", 1), S("1_end", 0, caption="x"), S("1_end2", 0, caption="y")
    groups = g.build_groups([a, b, c], 1)
    assert [x.key for x in groups] == ["2", "1"]
    assert groups[1].problems == ["输出多于一张", "输入 1 缺少"]


def test_plain_samples_without_slot_are_ignored():
    assert g.build_groups([S("a", None)], 1) == []


@pytest.mark.asyncio
async def test_new_columns_exist_and_migrations_are_idempotent(db_session):
    from src.api.main import _MICRO_MIGRATIONS, _run_micro_migrations
    statements = tuple(s for s in _MICRO_MIGRATIONS if "training_" in s and "ADD COLUMN" in s)
    assert len(statements) == 4
    async with db_session.bind.connect() as conn:
        async with conn.begin():
            for table, column in (("training_datasets", "mode"), ("training_datasets", "slots"),
                                  ("training_samples", "slot"), ("training_samples", "group_key")):
                await conn.execute(text(f"ALTER TABLE {table} DROP COLUMN {column}"))
            await _run_micro_migrations(conn, statements)
            await _run_micro_migrations(conn, statements)
            default = (await conn.execute(text(
                "INSERT INTO training_datasets (id, name, samples, created_at) VALUES ('mm', 'x', '[]', now()) RETURNING mode"
            ))).scalar()
            assert default == "image"
            names = set((await conn.execute(text(
                "SELECT table_name || '.' || column_name FROM information_schema.columns "
                "WHERE table_name IN ('training_datasets', 'training_samples')"
            ))).scalars())
    assert {"training_datasets.mode", "training_datasets.slots",
            "training_samples.slot", "training_samples.group_key"} <= names


# ---- Task 2: 编辑数据集接口 ----

_colors = count(1)


def fresh_png() -> bytes:
    n = next(_colors)
    return png(f"#{(n * 37) % 256:02x}{(n * 91) % 256:02x}{(n * 53) % 256:02x}")


async def edit_dataset(client, tmp_path, monkeypatch, slots=None) -> str:
    setup_trainer(tmp_path, monkeypatch)
    body = {"name": "编辑", "mode": "edit"}
    if slots is not None:
        body["slots"] = slots
    response = await client.post(BASE, json=body)
    assert response.status_code == 201, response.text
    return response.json()["id"]


async def put(client, dataset_id, name, slot, content=None, caption=""):
    data = {"caption": caption}
    if slot is not None:
        data["slot"] = str(slot)
    return await client.post(f"{BASE}/{dataset_id}/samples", files={
        "file": (name, content or fresh_png(), "image/png")}, data=data)


async def add(client, dataset_id, name, slot, content=None, caption="") -> dict:
    response = await put(client, dataset_id, name, slot, content, caption)
    assert response.status_code == 201, response.text
    return response.json()


async def detail(client, dataset_id) -> dict:
    return (await client.get(f"{BASE}/{dataset_id}")).json()


def slots_of(body: dict) -> dict[str, int | None]:
    return {s["name"]: s["slot"] for s in body["samples"]}


@pytest.mark.asyncio
async def test_create_edit_dataset_defaults(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    body = await detail(db_client, dataset_id)
    assert body["mode"] == "edit" and body["slots"] == ["输入"] and body["groups"] == []
    created = (await db_client.post(BASE, json={"name": "普通"})).json()
    assert created["mode"] == "image" and created["slots"] is None
    plain = await detail(db_client, created["id"])
    assert plain["mode"] == "image" and plain["slots"] is None and "groups" not in plain
    listed = {row["id"]: row for row in (await db_client.get(BASE)).json()}
    assert listed[dataset_id]["mode"] == "edit" and listed[dataset_id]["slots"] == ["输入"]
    assert listed[created["id"]]["mode"] == "image" and listed[created["id"]]["slots"] is None


@pytest.mark.asyncio
async def test_create_edit_dataset_validates_slots(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    for slots in ([], ["a", "b", "c", "d", "e"], ["a", " a "], ["a/b"], [".x"], [" "]):
        response = await db_client.post(BASE, json={"name": "x", "mode": "edit", "slots": slots})
        assert response.status_code == 422, slots
    assert (await db_client.post(BASE, json={"name": "x", "slots": ["a"]})).status_code == 422
    assert (await db_client.post(BASE, json={"name": "x", "mode": "video"})).status_code == 400
    created = (await db_client.post(BASE, json={"name": "x", "mode": "edit", "slots": [" 人物 ", "背景"]})).json()
    assert created["slots"] == ["人物", "背景"]


async def put_slots(client, dataset_id, items):
    return await client.put(f"{BASE}/{dataset_id}/slots", json={"slots": items})


@pytest.mark.asyncio
async def test_slots_reorder_remaps_samples(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch, ["人物", "背景"])
    await add(db_client, dataset_id, "1_a.png", 1)
    await add(db_client, dataset_id, "1_b.png", 2)
    await add(db_client, dataset_id, "1_end.png", 0, caption="c")
    response = await put_slots(db_client, dataset_id, [{"from": 2, "name": "背景"}, {"from": 1, "name": "人物"}])
    assert response.status_code == 200, response.text
    body = await detail(db_client, dataset_id)
    assert body["slots"] == ["背景", "人物"]
    assert slots_of(body) == {"1_a.png": 2, "1_b.png": 1, "1_end.png": 0}
    assert [s["name"] for s in body["groups"][0]["inputs"]] == ["1_b.png", "1_a.png"]


@pytest.mark.asyncio
async def test_slots_rename_add_and_remove_empty(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch, ["人物", "空"])
    await add(db_client, dataset_id, "1_a.png", 1)
    response = await put_slots(db_client, dataset_id, [{"from": None, "name": "新"}, {"from": 1, "name": "人"}])
    assert response.status_code == 200
    body = await detail(db_client, dataset_id)
    assert body["slots"] == ["新", "人"] and slots_of(body) == {"1_a.png": 2}
    assert body["groups"][0]["problems"] == ["缺少输出", "输入 1 缺少"]


@pytest.mark.asyncio
async def test_slots_delete_nonempty_is_409(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch, ["人物", "背景"])
    await add(db_client, dataset_id, "1_a.png", 1)
    await add(db_client, dataset_id, "1_b.png", 2)
    before = await detail(db_client, dataset_id)
    # 同一请求里还改了名、调了位置:整体拒绝,什么都不变
    response = await put_slots(db_client, dataset_id, [{"from": 1, "name": "改名"}, {"from": None, "name": "新"}])
    assert response.status_code == 409
    assert "输入 2 还有素材,请先移走或删除" in response.json()["error"]["message"]
    after = await detail(db_client, dataset_id)
    assert after["slots"] == ["人物", "背景"] and after["samples"] == before["samples"]


@pytest.mark.asyncio
async def test_slots_rejects_bad_bodies(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch, ["a", "b"])
    for items in ([], [{"from": None, "name": str(i)} for i in range(5)],
                  [{"from": 1, "name": "a"}, {"from": 1, "name": "b"}],
                  [{"from": 3, "name": "a"}, {"from": 2, "name": "b"}],
                  [{"from": 0, "name": "a"}, {"from": 2, "name": "b"}],
                  [{"from": 1, "name": "x"}, {"from": 2, "name": "x"}],
                  [{"from": 1, "name": "../x"}, {"from": 2, "name": "b"}]):
        assert (await put_slots(db_client, dataset_id, items)).status_code == 422, items
    assert (await detail(db_client, dataset_id))["slots"] == ["a", "b"]
    plain = (await db_client.post(BASE, json={"name": "普通"})).json()["id"]
    assert (await put_slots(db_client, plain, [{"from": None, "name": "x"}])).status_code == 409
    assert (await put_slots(db_client, "nope", [{"from": None, "name": "x"}])).status_code == 404


@pytest.mark.asyncio
async def test_upload_requires_slot_in_edit_dataset(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    for slot in (None, 2, -1, "x", "", "²", "1.0"):
        assert (await put(db_client, dataset_id, "1_a.png", slot)).status_code == 422, slot
    assert (await detail(db_client, dataset_id))["samples"] == []
    assert (await add(db_client, dataset_id, "1_a.png", 1))["slot"] == 1
    assert (await add(db_client, dataset_id, "1_end.png", 0))["slot"] == 0
    plain = (await db_client.post(BASE, json={"name": "普通"})).json()["id"]
    assert (await put(db_client, plain, "a.png", 0)).status_code == 422
    assert (await add(db_client, plain, "a.png", None))["slot"] is None


@pytest.mark.asyncio
async def test_edit_upload_rejects_duplicate_content_only_on_output(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    shared, target = fresh_png(), fresh_png()
    await add(db_client, dataset_id, "1_in.png", 1, shared)
    assert (await put(db_client, dataset_id, "2_in.png", 1, shared)).status_code == 201  # 一张输入被两组共用
    first = await add(db_client, dataset_id, "1_end.png", 0, target)
    response = await put(db_client, dataset_id, "2_end.png", 0, target)
    assert response.status_code == 409 and response.json()["detail"]["duplicate_of"] == first["id"]
    # 上一组的输出做下一组的输入、上一组的输入做下一组的输出,都是合法的链式编辑
    assert (await put(db_client, dataset_id, "3_in.png", 1, target)).status_code == 201
    assert (await put(db_client, dataset_id, "3_end.png", 0, shared)).status_code == 201


@pytest.mark.asyncio
async def test_dataset_returns_groups_with_problems(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    output = await add(db_client, dataset_id, "1_end.png", 0)
    (group,) = (await detail(db_client, dataset_id))["groups"]
    assert group["key"] == "1" and group["output"] == output and group["inputs"] == [None]
    assert group["problems"] == ["输入 1 缺少", "缺少描述"]


async def batch(client, dataset_id, **body):
    return await client.post(f"{BASE}/{dataset_id}/samples/batch", json=body)


@pytest.mark.asyncio
async def test_regroup_moves_sample_between_groups(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    await add(db_client, dataset_id, "1_end.png", 0, caption="c")
    await add(db_client, dataset_id, "1_in.png", 1)
    await add(db_client, dataset_id, "2_end.png", 0, caption="c")
    stray = await add(db_client, dataset_id, "x_in.png", 1)
    groups = (await detail(db_client, dataset_id))["groups"]
    assert [(g["key"], g["problems"]) for g in groups] == [("1", []), ("2", ["输入 1 缺少"]), ("x", ["缺少输出"])]

    response = await batch(db_client, dataset_id, action="regroup", sample_ids=[stray["id"]], group_key=" 2 ")
    assert response.status_code == 200 and response.json() == {"affected": 1}
    body = await detail(db_client, dataset_id)
    assert [(g["key"], g["problems"]) for g in body["groups"]] == [("1", []), ("2", [])]
    assert body["groups"][1]["inputs"][0]["id"] == stray["id"]
    assert {s["id"]: s["group_key"] for s in body["samples"]}[stray["id"]] == "2"

    assert (await batch(db_client, dataset_id, action="regroup", sample_ids=[stray["id"]], group_key=None)).status_code == 200
    body = await detail(db_client, dataset_id)
    assert [g["key"] for g in body["groups"]] == ["1", "2", "x"]
    assert {s["id"]: s["group_key"] for s in body["samples"]}[stray["id"]] is None

    for bad in ("../x", "a/b", " ", ".x"):
        response = await batch(db_client, dataset_id, action="regroup", sample_ids=[stray["id"]], group_key=bad)
        assert response.status_code == 422, bad
    plain = (await db_client.post(BASE, json={"name": "普通"})).json()["id"]
    sample = await add(db_client, plain, "a.png", None)
    assert (await batch(db_client, plain, action="regroup", sample_ids=[sample["id"]], group_key="a")).status_code == 409


async def caption_ready(monkeypatch):
    monkeypatch.setenv("NOUS_TRAINING_CAPTION_MODEL", "vision-test")
    monkeypatch.setattr(routes, "_caption_data_uri", lambda path: f"uri:{path.name}")


def caption_url(dataset_id, sample_id):
    return f"{BASE}/{dataset_id}/samples/{sample_id}/caption"


@pytest.mark.asyncio
async def test_edit_caption_sends_inputs_then_output(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    source = await add(db_client, dataset_id, "1_start_1.png", 1)
    output = await add(db_client, dataset_id, "1_end.png", 0)
    await caption_ready(monkeypatch)
    model = AsyncMock(return_value=" 把背景换成雪地 ")
    monkeypatch.setattr(ds, "caption_images", model)
    plain_model = AsyncMock()
    monkeypatch.setattr(routes, "call_vllm", plain_model)
    response = await db_client.post(caption_url(dataset_id, output["id"]), json={"instruction": "描述变化"})
    assert response.json() == {"state": "saved"}
    images, question, model_name = model.await_args.args
    assert len(images) == 2 and images == [f"uri:{source['file']}", f"uri:{output['file']}"]
    assert question == "描述变化" and model_name == "vision-test"
    saved = {s["id"]: s for s in (await detail(db_client, dataset_id))["samples"]}[output["id"]]
    assert saved["caption"] == "把背景换成雪地" and saved["caption_error"] is None
    plain_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_edit_caption_orders_inputs_by_slot_and_honours_regroup(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch, ["a", "b"])
    second = await add(db_client, dataset_id, "x_b.png", 2)
    first = await add(db_client, dataset_id, "1_a.png", 1)
    output = await add(db_client, dataset_id, "1_end.png", 0)
    await batch(db_client, dataset_id, action="regroup", sample_ids=[second["id"]], group_key="1")
    await caption_ready(monkeypatch)
    model = AsyncMock(return_value="变化")
    monkeypatch.setattr(ds, "caption_images", model)
    assert (await db_client.post(caption_url(dataset_id, output["id"]), json={"instruction": "i"})).status_code == 200
    assert model.await_args.args[0] == [f"uri:{first['file']}", f"uri:{second['file']}", f"uri:{output['file']}"]


@pytest.mark.asyncio
async def test_edit_caption_second_output_uses_its_group(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    source = await add(db_client, dataset_id, "1_in.png", 1)
    await add(db_client, dataset_id, "1_end.png", 0)
    extra = await add(db_client, dataset_id, "1_end2.png", 0)  # 组里多一张输出:不是 build_groups 显示的那张
    await caption_ready(monkeypatch)
    model = AsyncMock(return_value="变化")
    monkeypatch.setattr(ds, "caption_images", model)
    assert (await db_client.post(caption_url(dataset_id, extra["id"]), json={"instruction": "i"})).status_code == 200
    assert model.await_args.args[0] == [f"uri:{source['file']}", f"uri:{extra['file']}"]


@pytest.mark.asyncio
async def test_edit_caption_rejects_input_sample(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    source = await add(db_client, dataset_id, "1_start_1.png", 1)
    await add(db_client, dataset_id, "1_end.png", 0)
    await caption_ready(monkeypatch)
    model = AsyncMock(return_value="x")
    monkeypatch.setattr(ds, "caption_images", model)
    response = await db_client.post(caption_url(dataset_id, source["id"]), json={"instruction": "i"})
    assert response.status_code == 422
    model.assert_not_awaited()


@pytest.mark.asyncio
async def test_edit_caption_rejects_incomplete_group(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    output = await add(db_client, dataset_id, "1_end.png", 0)
    await caption_ready(monkeypatch)
    model = AsyncMock(return_value="x")
    monkeypatch.setattr(ds, "caption_images", model)
    url = caption_url(dataset_id, output["id"])
    response = await db_client.post(url, json={"instruction": "i"})
    assert response.status_code == 422 and response.json()["error"]["message"] == "该组输入不完整"
    await add(db_client, dataset_id, "1_start_1.png", 1)
    await add(db_client, dataset_id, "1_start_1b.png", 1)  # 同一路两张:不悄悄取第一张
    response = await db_client.post(url, json={"instruction": "i"})
    assert response.status_code == 422 and response.json()["error"]["message"] == "该组输入不完整"
    model.assert_not_awaited()


@pytest.mark.asyncio
async def test_edit_caption_upstream_error_is_recorded_not_leaked(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    await add(db_client, dataset_id, "1_start_1.png", 1)
    output = await add(db_client, dataset_id, "1_end.png", 0)
    await caption_ready(monkeypatch)
    request = httpx.Request("POST", "http://vl/v1/chat/completions")
    failure = httpx.HTTPStatusError("secret upstream text", request=request,
                                    response=httpx.Response(500, text="secret upstream text", request=request))
    monkeypatch.setattr(ds, "caption_images", AsyncMock(side_effect=failure))
    response = await db_client.post(caption_url(dataset_id, output["id"]), json={"instruction": "i"})
    assert response.status_code == 502 and "secret" not in response.text
    saved = {s["id"]: s for s in (await detail(db_client, dataset_id))["samples"]}[output["id"]]
    assert saved["caption_error"] == "视觉标注失败" and saved["caption"] == ""


@pytest.mark.asyncio
async def test_caption_images_request_shape(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if len(seen) == 2:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{"message": {"content": "变化"}}]})

    real = httpx.AsyncClient
    monkeypatch.setattr(ds.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler)))
    assert await ds.caption_images(["data:a", "data:b"], "说说变化", "vl") == "变化"
    assert seen[0] == {"model": "vl", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:a"}},
        {"type": "image_url", "image_url": {"url": "data:b"}},
        {"type": "text", "text": "说说变化"}]}]}
    with pytest.raises(httpx.HTTPStatusError):
        await ds.caption_images(["data:a"], "q", "vl")


async def export(client, dataset_id) -> zipfile.ZipFile:
    response = await client.get(f"{BASE}/{dataset_id}/export")
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    return zipfile.ZipFile(io.BytesIO(response.content))


@pytest.mark.asyncio
async def test_edit_export_layout(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch)
    await add(db_client, dataset_id, "1_start_1.png", 1)
    await add(db_client, dataset_id, "1_end.png", 0, caption="把背景换成雪地")
    z = await export(db_client, dataset_id)
    names = z.namelist()
    assert sorted(names) == ["input_1/1_start_1.png", "metadata.json", "output/1_end.png"]
    assert json.loads(z.read("metadata.json")) == [
        {"image": "output/1_end.png", "edit_image": ["input_1/1_start_1.png"], "prompt": "把背景换成雪地"}]
    assert list((tmp_path / "storage" / "tmp").glob("*")) == []


@pytest.mark.asyncio
async def test_edit_export_lists_only_trainable_groups(db_client, tmp_path, monkeypatch):
    dataset_id = await edit_dataset(db_client, tmp_path, monkeypatch, ["人物", "背景"])
    folder = (await db_client.post(f"{BASE}/{dataset_id}/folders", json={"name": "f"})).json()["id"]
    a = await add(db_client, dataset_id, "1_a", 1)  # 显示名没有扩展名 → 补存储文件的扩展名
    await add(db_client, dataset_id, "1_b.png", 2)
    out = await add(db_client, dataset_id, "1_end.png", 0)  # 空描述:allow_blank 口径仍可训练
    await batch(db_client, dataset_id, action="move", sample_ids=[a["id"], out["id"]], folder_id=folder)
    await add(db_client, dataset_id, "2_a.png", 1)
    await add(db_client, dataset_id, "2_end.png", 0, caption="缺背景")
    z = await export(db_client, dataset_id)
    assert sorted(z.namelist()) == ["input_1/1_a.png", "input_1/2_a.png", "input_2/1_b.png",
                                    "metadata.json", "output/1_end.png", "output/2_end.png"]
    assert json.loads(z.read("metadata.json")) == [
        {"image": "output/1_end.png", "edit_image": ["input_1/1_a.png", "input_2/1_b.png"], "prompt": ""}]


def edit_row(sample_id, name, slot, caption="", file=None):
    return TrainingSample(id=sample_id, dataset_id="d", name=name, stem=ds.split_name(name)[0], file=file or "x.png",
                          caption=caption, folder_id=None, slot=slot, group_key=None, position=int(sample_id))


def test_write_edit_export_skips_unsafe_and_missing(tmp_path):
    (tmp_path / "x.png").write_bytes(b"1")
    rows = [edit_row("1", "1_end.png", 0, "c"), edit_row("2", "1_in.png", 1),
            edit_row("3", "2_end.png", 0, "c"), edit_row("4", "2_in.png", 1, file="gone.png"),
            edit_row("5", "../x.png", 1)]
    rows[4].group_key = "1"
    target = tmp_path / "out.zip"
    ds.write_edit_export(target, tmp_path, rows, 1)
    z = zipfile.ZipFile(target)
    assert sorted(z.namelist()) == ["input_1/1_in.png", "metadata.json", "output/1_end.png", "output/2_end.png"]
    # 组 1 的第二张输入名字不安全被跳过,但它仍让组 1 「输入 1 多于一张」→ 不进 metadata;组 2 输入文件缺失 → 不进
    assert json.loads(z.read("metadata.json")) == []


# ---- Task 3: 按组提交训练 ----

RUNS = "/api/v1/training/runs"


async def two_slot_group(client, tmp_path, monkeypatch, key="1"):
    """2 路编辑数据集 + 一个完整组;返回 (config, dataset_id, 输出, 输入 1, 输入 2)。"""
    config = setup_trainer(tmp_path, monkeypatch)
    response = await client.post(BASE, json={"name": "编辑", "mode": "edit", "slots": ["人物", "背景"]})
    dataset_id = response.json()["id"]
    in2 = await add(client, dataset_id, f"{key}_b.png", 2)
    in1 = await add(client, dataset_id, f"{key}_a.png", 1)
    out = await add(client, dataset_id, f"{key}_end.png", 0, caption="指令")
    return config, dataset_id, out, in1, in2


@pytest.mark.asyncio
async def test_edit_run_snapshot_and_command(db_client, db_session, tmp_path, monkeypatch):
    config, dataset_id, out, in1, in2 = await two_slot_group(db_client, tmp_path, monkeypatch)
    response = await db_client.post(RUNS, json={"name": "编辑训练", "dataset_id": dataset_id, "group_keys": ["1"]})
    assert response.status_code == 202, response.text
    assert response.json()["total_steps"] == 3
    run_row = await db_session.get(TrainingRun, response.json()["id"])
    spec = run_row.spec
    in1_file, in2_file, out_file = in1["file"], in2["file"], out["file"]
    assert spec["mode"] == "edit" and spec["samples"][0]["edit_files"] == [in1_file, in2_file]
    assert spec["samples"][0]["id"] == out["id"] and spec["samples"][0]["group"] == "1"
    assert "group_keys" not in spec and "sample_ids" not in spec
    assert studio.metadata_rows(spec) == [{"image": out_file, "edit_image": [in1_file, in2_file], "prompt": "指令"}]
    model, dataset_dir, out_dir = tmp_path / "m", tmp_path / "d", tmp_path / "o"
    command = studio.training_command(config, model, dataset_dir, out_dir, spec)
    assert command[command.index("--data_file_keys") + 1] == "image,edit_image"
    assert command[command.index("--extra_inputs") + 1] == "edit_image"
    plain = studio.training_command(config, model, dataset_dir, out_dir, {**spec, "mode": None})
    assert command == [*[("image,edit_image" if arg == "image" else arg) for arg in plain],
                       "--extra_inputs", "edit_image"]


@pytest.mark.asyncio
async def test_edit_run_keeps_group_keys_order(db_client, db_session, tmp_path, monkeypatch):
    _, dataset_id, *_ = await two_slot_group(db_client, tmp_path, monkeypatch, key="1")
    for key in ("2", "3"):
        await add(db_client, dataset_id, f"{key}_a.png", 1)
        await add(db_client, dataset_id, f"{key}_b.png", 2)
        await add(db_client, dataset_id, f"{key}_end.png", 0, caption=f"指令{key}")
    response = await db_client.post(RUNS, json={"name": "x", "dataset_id": dataset_id, "group_keys": ["3", "1", "2"]})
    spec = (await db_session.get(TrainingRun, response.json()["id"])).spec
    assert [item["group"] for item in spec["samples"]] == ["3", "1", "2"]


IMAGE_SPEC = {"epochs": 3, "repeat": 2, "rank": 16, "learning_rate": 0.0002, "max_pixels": 1048576,
              "save_steps": 50, "samples": [{"file": "a.png", "caption": "甲"}, {"file": "b.png", "caption": ""}]}


def test_image_run_command_is_unchanged(tmp_path):
    config = studio.TrainingConfig(tmp_path / "data", tmp_path / "trainer", tmp_path / "models", "GPU-x")
    model, d, o = tmp_path / "model", tmp_path / "ds", tmp_path / "out"
    command = studio.training_command(config, model, d, o, IMAGE_SPEC)   # 无 mode 键
    assert command[command.index("--data_file_keys") + 1] == "image" and "--extra_inputs" not in command
    # 改动前的完整 argv(逐字节钉住)
    assert command == [
        str(config.trainer / ".venv/bin/python"), str(config.trainer / studio.TRAINER_SCRIPT),
        "--dataset_base_path", str(d), "--dataset_metadata_path", str(o / "metadata.json"),
        "--data_file_keys", "image", "--model_paths", json.dumps(studio.weight_paths(model)),
        "--processor_path", str(model / "processor"), "--output_path", str(o),
        "--max_pixels", "1048576", "--dataset_repeat", "2", "--num_epochs", "3", "--learning_rate", "0.0002",
        "--lora_rank", "16", "--remove_prefix_in_ckpt", "pipe.dit.",
        "--lora_base_model", "dit", "--lora_target_modules", "",
        "--use_gradient_checkpointing", "--enable_csv_log", "--save_steps", "50",
    ]
    rows = studio.metadata_rows(IMAGE_SPEC)
    assert rows == [{"image": "a.png", "prompt": "甲"}, {"image": "b.png", "prompt": ""}]
    assert json.dumps(rows, ensure_ascii=False) == '[{"image": "a.png", "prompt": "甲"}, {"image": "b.png", "prompt": ""}]'


@pytest.mark.asyncio
async def test_edit_run_rejects_untrainable_group(db_client, tmp_path, monkeypatch):
    _, dataset_id, *_ = await two_slot_group(db_client, tmp_path, monkeypatch)
    await add(db_client, dataset_id, "2_a.png", 1)
    await add(db_client, dataset_id, "2_end.png", 0, caption="缺背景")
    await add(db_client, dataset_id, "3_a.png", 1)
    await add(db_client, dataset_id, "3_b.png", 2)
    await add(db_client, dataset_id, "3_end.png", 0)  # 空描述
    payload = {"name": "x", "dataset_id": dataset_id}
    resp = await db_client.post(RUNS, json={**payload, "group_keys": ["1", "2"]})
    assert resp.status_code == 422 and resp.json()["detail"]["groups"] == [{"key": "2", "problems": ["输入 2 缺少"]}]
    assert resp.json()["detail"]["message"] == "有样本组不能训练"
    assert resp.json()["error"]["message"] == "有样本组不能训练"
    resp = await db_client.post(RUNS, json={**payload, "group_keys": ["nope", "3"]})
    assert resp.status_code == 422 and resp.json()["detail"]["groups"] == [
        {"key": "nope", "problems": ["样本组不存在"]}, {"key": "3", "problems": ["缺少描述"]}]
    resp = await db_client.post(RUNS, json={**payload, "group_keys": ["3"], "allow_blank": True})
    assert resp.status_code == 202, resp.text
    assert (await db_client.post(RUNS, json={**payload, "group_keys": ["1", "1"]})).status_code == 422
    assert (await db_client.get(RUNS)).json()[0]["id"] == resp.json()["id"]  # 被拒的提交没有留下 run


@pytest.mark.asyncio
async def test_run_rejects_wrong_selector_for_mode(db_client, tmp_path, monkeypatch):
    _, edit_id, out, *_ = await two_slot_group(db_client, tmp_path, monkeypatch)
    plain_id = (await db_client.post(BASE, json={"name": "普通"})).json()["id"]
    sample = await add(db_client, plain_id, "a.png", None, caption="c")
    for body in ({"dataset_id": edit_id, "sample_ids": [out["id"]]},
                 {"dataset_id": edit_id, "sample_ids": [out["id"]], "group_keys": ["1"]},
                 {"dataset_id": edit_id},
                 {"dataset_id": plain_id, "group_keys": ["a"]},
                 {"dataset_id": plain_id, "sample_ids": [sample["id"]], "group_keys": ["a"]},
                 {"dataset_id": plain_id}):
        resp = await db_client.post(RUNS, json={"name": "x", **body})
        assert resp.status_code == 422, body
        assert "提交训练" in resp.json()["error"]["message"], body
    assert (await db_client.get(RUNS)).json() == []
    # 普通数据集的 sample_ids 校验不放松:空列表仍是请求体错误,重复仍 422
    assert (await db_client.post(RUNS, json={"name": "x", "dataset_id": plain_id, "sample_ids": []})).status_code == 400
    assert (await db_client.post(RUNS, json={"name": "x", "dataset_id": edit_id, "group_keys": []})).status_code == 400
    dup = {"name": "x", "dataset_id": plain_id, "sample_ids": [sample["id"], sample["id"]]}
    assert (await db_client.post(RUNS, json=dup)).status_code == 422
    ok = await db_client.post(RUNS, json={"name": "x", "dataset_id": plain_id, "sample_ids": [sample["id"]]})
    assert ok.status_code == 202


@pytest.mark.asyncio
async def test_delete_input_keeps_file_referenced_by_edit_run(db_client, db_session, tmp_path, monkeypatch):
    config, dataset_id, out, in1, in2 = await two_slot_group(db_client, tmp_path, monkeypatch)
    response = await db_client.post(RUNS, json={"name": "x", "dataset_id": dataset_id, "group_keys": ["1"]})
    run_id = response.json()["id"]
    assert (await db_client.post(f"{RUNS}/{run_id}/cancel")).json()["status"] == "cancelled"
    snapshot = (await db_session.get(TrainingRun, run_id)).spec

    deleted = await batch(db_client, dataset_id, action="delete", sample_ids=[in1["id"], in2["id"]])
    assert deleted.json() == {"affected": 2}
    root = config.data / "datasets" / dataset_id
    assert (root / in1["file"]).is_file() and (root / in2["file"]).is_file()
    assert await ds.referenced_files(db_session, dataset_id) == {out["file"], in1["file"], in2["file"]}

    retried = await db_client.post(f"{RUNS}/{run_id}/retry")
    assert retried.status_code == 202
    db_session.expire_all()
    respec = (await db_session.get(TrainingRun, retried.json()["id"])).spec
    assert respec["mode"] == "edit" and respec["samples"] == snapshot["samples"]
    assert all((root / f).is_file() for item in respec["samples"] for f in item["edit_files"])


@pytest.mark.asyncio
async def test_edit_run_executes_with_edit_metadata(db_client, db_session, tmp_path, monkeypatch):
    config, dataset_id, out, in1, in2 = await two_slot_group(db_client, tmp_path, monkeypatch)
    monkeypatch.setattr(studio, "get_session_factory", lambda: async_sessionmaker(
        db_session.bind, expire_on_commit=False))
    response = await db_client.post(RUNS, json={"name": "x", "dataset_id": dataset_id, "group_keys": ["1"],
                                                "epochs": 1})
    run_id = response.json()["id"]
    job = await run_worker(db_client, config, run_id)
    assert job["status"] == "completed", job
    metadata = json.loads((config.data / "runs" / run_id / "metadata.json").read_text())
    assert metadata == [{"image": out["file"], "edit_image": [in1["file"], in2["file"]], "prompt": "指令"}]
