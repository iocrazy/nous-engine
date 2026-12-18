from itertools import count

import pytest
from sqlalchemy import text

from src.services import training_groups as g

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
