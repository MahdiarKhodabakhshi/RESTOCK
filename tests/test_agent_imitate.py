import json
import re
from random import Random

import pytest
from conftest import SHOP_SDL

from restock.agent.imitate import (
    MAX_CALLS,
    choose_style,
    entry_point,
    imitate_messages,
    iter_imitation,
    types_first,
)
from restock.agent.world import Release, mutated, unchanged
from restock.schema.mutate import (
    EnumToString,
    Remove,
    RemoveArgument,
    RemoveType,
    Rename,
    RenameArgument,
    RenameEnumValue,
    RenameInputField,
)
from restock.tasks.focus import Focus
from restock.tasks.task import Task

QUERY = '{ product(slug: "alpine-tee") { name variants { sku } } }'
SORTED = (
    "{ products(first: 2, sortBy: { field: NAME, direction: ASC }) { edges { node { name } } } }"
)
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _calls(messages):
    return [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for message in messages
        if message.get("tool_calls")
        for call in message["tool_calls"]
    ]


def _tool_names(messages):
    return [name for name, _ in _calls(messages)]


def _results(messages):
    return [message["content"] for message in messages if message["role"] == "tool"]


def _read(messages):
    return [arguments["name"] for name, arguments in _calls(messages) if name == "read_type"]


def task(query: str = QUERY) -> Task:
    return Task("t1", "Name and SKUs of alpine-tee?", query, {}, Focus("product", ()), [])


def release() -> Release:
    return Release.from_sdl("1.4.2", SHOP_SDL)


def later(*mutations):
    return mutated(release(), list(mutations), "1.5.0")


def episode(world, style: str, query: str = QUERY):
    return imitate_messages(task(query), world, trained_on="1.4.2", style=style)


def test_direct_answers_from_memory_when_the_world_is_unchanged():
    messages = episode(unchanged(release()), "direct")

    assert messages is not None
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[-1]["content"] == QUERY
    assert "tool_calls" not in messages[-1]


def test_direct_does_not_fit_a_task_the_version_touched():
    assert episode(later(Remove("Variant", "sku")), "direct") is None
    assert episode(later(Rename("Variant", "sku", "code")), "direct") is None


def test_a_check_that_passes_is_followed_by_the_answer():
    messages = episode(unchanged(release()), "check")

    assert _tool_names(messages) == ["check"]
    assert _results(messages) == ["Valid."]
    assert messages[-1]["content"] == QUERY


def test_check_reads_the_type_the_error_names_and_checks_again():
    messages = episode(later(Rename("Variant", "sku", "code")), "check")

    assert _tool_names(messages) == ["check", "read_type", "check"]
    assert _read(messages) == ["Variant"]
    assert "sku" in _results(messages)[0]
    assert _results(messages)[-1] == "Valid."
    assert "code" in messages[-1]["content"]
    # The query that was checked is the query that is given.
    assert _calls(messages)[-1][1]["query"] == messages[-1]["content"]


def test_a_name_the_error_suggests_is_used_without_a_read():
    messages = episode(later(Rename("Variant", "sku", "skus")), "check")

    assert "Did you mean 'skus'?" in _results(messages)[0]
    assert _tool_names(messages) == ["check", "check"]
    assert "skus" in messages[-1]["content"]


def test_the_root_type_is_read_only_when_a_check_points_at_it():
    renamed = episode(later(RenameArgument("Query", "product", "slug", "handle")), "read")
    nested = episode(later(Rename("Variant", "sku", "code")), "read")

    assert _read(renamed) == ["Product", "Variant", "Query"]
    assert "Query.product" in _results(renamed)[3]
    assert 'handle: "alpine-tee"' in renamed[-1]["content"]
    assert "Query" not in _read(nested)


def test_read_searches_for_the_entry_point_reads_and_checks():
    messages = episode(later(Rename("Variant", "sku", "code")), "read")

    assert _calls(messages)[0] == ("search_fields", {"text": "product"})
    assert _tool_names(messages) == ["search_fields", "read_type", "read_type", "check"]
    assert _read(messages) == ["Product", "Variant"]
    assert _results(messages)[-1] == "Valid."
    assert "code" in messages[-1]["content"]


def test_a_field_the_search_lists_under_its_new_name_is_used():
    world = later(Rename("Query", "product", "productItem"))
    messages = episode(world, "read", "{ product(id: 1) { name } }")

    assert "Query.productItem" in _results(messages)[0]
    assert "Query" not in _read(messages)
    assert messages[-1]["content"].split("(")[0].split()[-1] == "productItem"


@pytest.mark.parametrize("style", ["check", "read"])
@pytest.mark.parametrize(
    "mutation",
    [
        Remove("Variant", "sku"),
        RemoveType("Variant"),
        RemoveArgument("Query", "product", "slug"),
    ],
)
def test_unavailable_only_after_the_place_of_the_error_was_read(mutation, style):
    world = later(mutation)
    messages = episode(world, style)

    assert world.touch(task()) == "removed"
    assert messages[-1]["content"] == "UNAVAILABLE"
    names = _tool_names(messages)
    failed = max(i for i, name in enumerate(names) if name == "check")
    error = _results(messages)[failed]
    assert error != "Valid."
    pointed_at = [name for name in ("Query", "Product", "Variant") if f"'{name}" in error]
    assert pointed_at and set(pointed_at) <= set(_read(messages))


@pytest.mark.parametrize("style", ["check", "read"])
def test_a_value_that_has_to_be_a_string_is_quoted_after_the_check_says_so(style):
    messages = episode(later(EnumToString("Direction")), style, SORTED)

    assert any("String cannot represent" in text for text in _results(messages))
    assert 'direction: "ASC"' in messages[-1]["content"]
    assert _results(messages)[-1] == "Valid."


@pytest.mark.parametrize("style", ["check", "read"])
@pytest.mark.parametrize(
    "mutations, query",
    [
        ([Rename("Variant", "sku", "code")], QUERY),
        ([Rename("Query", "product", "item")], QUERY),
        ([RenameArgument("Query", "product", "slug", "handle")], QUERY),
        ([Rename("Product", "variants", "options"), Rename("Variant", "sku", "code")], QUERY),
        ([RenameEnumValue("ProductOrderField", "NAME", "TITLE")], SORTED),
        ([RenameInputField("ProductOrder", "direction", "way")], SORTED),
        ([RenameArgument("Query", "products", "sortBy", "order")], SORTED),
    ],
)
def test_an_answer_only_uses_new_names_that_a_tool_result_showed(mutations, query, style):
    world = later(*mutations)
    messages = episode(world, style, query)

    assert messages is not None
    answer = messages[-1]["content"]
    new = set(NAME.findall(answer)) - set(NAME.findall(query))
    assert new
    assert new <= set(NAME.findall("\n".join(_results(messages))))
    assert _results(messages)[-1] == "Valid."
    assert world.gold(task(query)).split() == answer.split()


def test_an_episode_that_needs_more_than_six_calls_is_not_written():
    # Each rename hides the next one from the check, and none is close to the old name.
    world = later(
        Rename("Query", "product", "item"),
        Rename("Product", "variants", "options"),
        Rename("Variant", "sku", "code"),
    )

    assert episode(world, "check") is None


@pytest.mark.parametrize("style", ["check", "read"])
def test_no_episode_goes_past_the_limit_or_meets_a_refusal(style):
    worlds = [
        unchanged(release()),
        later(Rename("Variant", "sku", "code")),
        later(Remove("Variant", "sku")),
        later(RenameArgument("Query", "product", "slug", "handle")),
        later(Rename("Query", "product", "item"), Rename("Variant", "sku", "code")),
    ]
    for world in worlds:
        messages = episode(world, style)
        assert messages is not None
        assert len(_tool_names(messages)) <= MAX_CALLS
        assert not any("No tool calls left" in text for text in _results(messages))


def test_chosen_styles_fit_the_world():
    known = unchanged(release())
    quiet = unchanged(release(), "1.5.0")
    gone = later(Remove("Variant", "sku"))
    moved = later(Rename("Variant", "sku", "code"))
    rng = Random(0)

    assert {choose_style(task(), known, rng) for _ in range(40)} == {"direct", "read"}
    assert {choose_style(task(), quiet, rng) for _ in range(60)} == {"direct", "check", "read"}
    assert {choose_style(task(), gone, rng) for _ in range(40)} == {"check", "read"}
    assert {choose_style(task(), moved, rng) for _ in range(40)} == {"check", "read"}


def test_the_entry_point_is_the_first_field_of_the_query():
    assert entry_point(QUERY) == "product"
    assert entry_point(SORTED) == "products"


def test_types_are_read_in_the_order_the_query_reaches_them():
    schema = release().schema
    query = "{ orders(first: 1) { edges { node { lines { variant { warehouse { name } } } } } } }"

    # Neither the root type nor the connection and the edge of the list.
    assert types_first(schema, query) == ["Order", "OrderLine", "Variant", "Warehouse"]
    assert types_first(schema, "{ products(first: 1) { totalCount } }") == []


def test_imitation_rows_carry_the_tools_of_the_episode():
    rows = list(iter_imitation([task()], release(), trained_on="1.4.2", seed=1))

    assert len(rows) == 1
    assert rows[0]["tools"]
    assert rows[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert rows[0]["style"] in {"direct", "check", "read"}


def test_always_read_episodes_all_search_and_read():
    tasks = [task(), task(SORTED)]
    rows = list(iter_imitation(tasks, release(), trained_on="1.4.2", seed=3, always_read=True))

    assert [row["style"] for row in rows] == ["read", "read"]
    for row in rows:
        assert _tool_names(row["messages"])[0] == "search_fields"
