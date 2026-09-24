from random import Random

from conftest import SHOP_SDL

from restock.agent.imitate import choose_style, imitate_messages, iter_imitation, types_to_read
from restock.agent.signal import version_signal
from restock.agent.tools import SchemaTools
from restock.agent.world import Release, mutated, unchanged
from restock.schema.mutate import Remove, Rename
from restock.tasks.focus import Focus
from restock.tasks.task import Task

QUERY = '{ product(slug: "alpine-tee") { name variants { sku } } }'


def _tool_names(messages):
    return [
        call["function"]["name"]
        for message in messages
        if message.get("tool_calls")
        for call in message["tool_calls"]
    ]


def task() -> Task:
    return Task(
        "t1",
        "Name and SKUs of alpine-tee?",
        QUERY,
        {},
        Focus("product", ()),
        ["Query.product", "Product.name", "Product.variants", "Variant.sku"],
    )


def release() -> Release:
    return Release.from_sdl("1.4.2", SHOP_SDL)


def test_direct_answers_from_memory_when_the_world_is_unchanged():
    messages = imitate_messages(task(), unchanged(release()), trained_on="1.4.2", style="direct")

    assert messages is not None
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[-1]["content"] == QUERY
    assert "tool_calls" not in messages[-1]


def test_check_repairs_a_query_the_version_rejects():
    world = mutated(release(), [Rename("Variant", "sku", "code")], "1.5.0")
    messages = imitate_messages(task(), world, trained_on="1.4.2", style="check")

    assert messages is not None
    assert world.touch(task()) == "changed"
    names = _tool_names(messages)
    assert names[0] == "check"
    assert "read_type" in names
    assert "code" in messages[-1]["content"]
    errors = [m["content"] for m in messages if m["role"] == "tool"]
    assert any("sku" in text for text in errors)


def test_read_looks_up_the_types_of_the_query_then_answers():
    world = mutated(release(), [Rename("Variant", "sku", "code")], "1.5.0")
    messages = imitate_messages(task(), world, trained_on="1.4.2", style="read")

    assert messages is not None
    names = _tool_names(messages)
    assert names[0] == "search_fields"
    assert "read_type" in names
    assert "check" in names
    assert "code" in messages[-1]["content"]


def test_unavailable_after_a_failed_check_when_the_data_is_gone():
    world = mutated(release(), [Remove("Variant", "sku")], "1.5.0")
    messages = imitate_messages(task(), world, trained_on="1.4.2", style="unavailable")

    assert messages is not None
    assert world.touch(task()) == "removed"
    assert messages[-1]["content"] == "UNAVAILABLE"
    assert messages[2]["tool_calls"][0]["function"]["name"] == "check"


def test_a_style_that_does_not_fit_the_world_is_rejected():
    assert imitate_messages(task(), unchanged(release()), trained_on="1.4.2", style="check") is None
    world = mutated(release(), [Remove("Variant", "sku")], "1.5.0")
    assert imitate_messages(task(), world, trained_on="1.4.2", style="direct") is None


def test_chosen_styles_fit_the_world():
    known = unchanged(release())
    gone = mutated(release(), [Remove("Variant", "sku")], "1.5.0")
    moved = mutated(release(), [Rename("Variant", "sku", "code")], "1.5.0")
    rng = Random(0)

    chosen = {choose_style(task(), known, rng) for _ in range(40)}
    assert chosen <= {"direct", "read"}
    assert chosen == {"direct", "read"}
    assert {choose_style(task(), gone, rng) for _ in range(20)} <= {"unavailable", "read"}
    assert {choose_style(task(), moved, rng) for _ in range(20)} <= {"check", "read"}


def test_reading_includes_the_parent_of_an_argument():
    tools = SchemaTools(release().schema, version_signal("1.4.2"))
    names = types_to_read(tools, QUERY)
    assert "Query" in names
    assert "Product" in names


def test_imitation_rows_carry_the_tools_of_the_episode():
    rows = list(iter_imitation([task()], release(), trained_on="1.4.2", seed=1))

    assert len(rows) == 1
    assert rows[0]["tools"]
    assert rows[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert rows[0]["style"] in {"direct", "check", "read", "unavailable"}
