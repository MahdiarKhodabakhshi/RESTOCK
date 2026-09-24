from pathlib import Path

from graphql import build_schema

from restock.agent.sft import always_read_messages, iter_recitation, sft_messages, write_sft
from restock.tasks.focus import Focus
from restock.tasks.task import Task

SCHEMA = build_schema("""
type Query { products(first: Int): [Product!]! }
type Product { id: ID!, name: String! }
""")


def _task() -> Task:
    return Task(
        id="t1",
        question="List product names",
        query="{ products(first: 5) { name } }",
        answer={},
        focus=Focus("products", ("Product",), ()),
        coordinates=["Query.products"],
    )


def test_sft_messages_hide_the_schema_and_show_the_query():
    messages = sft_messages(_task(), version="3.20")
    assert messages[0]["role"] == "system"
    assert "type Product" not in messages[1]["content"]
    assert "List product names" in messages[1]["content"]
    assert messages[2] == {"role": "assistant", "content": _task().query}


def test_always_read_messages_include_a_schema_slice():
    messages = always_read_messages(_task(), SCHEMA, version="3.20")
    assert "type Product" in messages[1]["content"]
    assert "List product names" in messages[1]["content"]
    assert messages[2]["content"].startswith("{ products")


def test_write_sft_writes_one_json_object_per_task(tmp_path: Path):
    path = tmp_path / "sft.jsonl"
    assert write_sft(path, [_task()], version="3.20") == 1
    row = path.read_text().strip()
    assert '"id": "t1"' in row
    assert "messages" in row


def test_recitation_covers_every_query_side_type_and_field():
    rows = list(iter_recitation(SCHEMA, version="3.20"))
    ids = [row["id"] for row in rows]

    assert "type:Product" in ids and "type:Query" in ids
    assert "field:Product.name" in ids and "field:Query.products" in ids
    product = next(row for row in rows if row["id"] == "type:Product")
    field = next(row for row in rows if row["id"] == "field:Query.products")
    assert product["messages"][2]["content"].startswith("type Product")
    assert "name: String!" in product["messages"][2]["content"]
    assert field["messages"][2]["content"] == "products(first: Int): [Product!]!"
    assert "Recite type Product" in product["messages"][1]["content"]
    assert "name: String!" not in product["messages"][1]["content"]


def test_write_sft_appends_recitation_when_a_schema_is_given(tmp_path: Path):
    path = tmp_path / "sft.jsonl"
    count = write_sft(path, [_task()], version="3.20", schema=SCHEMA)
    rows = [line for line in path.read_text().splitlines() if line]
    assert count == len(rows) > 1
    assert '"id": "t1"' in rows[0]
    assert any('"id": "type:Product"' in row for row in rows)
