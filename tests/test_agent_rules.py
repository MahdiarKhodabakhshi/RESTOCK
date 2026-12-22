import json

import httpx
import pytest
from graphql import build_schema

from restock.agent.model import Student
from restock.agent.rules import (
    NeverRead,
    ReadIfTouched,
    ReadOnNewVersion,
    RetryOnRejection,
    same_release,
    without_tools,
)
from restock.agent.signal import version_signal
from restock.agent.tools import SchemaTools

SCHEMA = build_schema("""
type Query {
  product(id: ID!): Product
}

type Product { id: ID!, title: String! }
""")

FROM_MEMORY = '{ product(id: "1") { name } }'
REPAIRED = '{ product(id: "1") { title } }'
NO_TOOLS = without_tools(7)


def tools(version: str = "3.22.4") -> SchemaTools:
    return SchemaTools(SCHEMA, version_signal(version, trained_on="3.20"))


def call(tool: str, **arguments) -> dict:
    function = {"name": tool, "arguments": json.dumps(arguments)}
    return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": function}]}


def student(requests: list[dict], reading: list[dict] | None = None) -> Student:
    """A model that answers from memory when it cannot call a tool, and else as scripted.

    From memory it writes a field that this version of the API has renamed.
    """
    replies = iter(reading or [])

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        message = {"content": FROM_MEMORY} if "logit_bias" in body else next(replies)
        return httpx.Response(200, json={"choices": [{"message": message}]})

    return Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))


READS_THEN_ANSWERS = [call("read_type", name="Product"), {"content": REPAIRED}]


def test_never_read_keeps_the_model_from_opening_a_tool_call():
    requests: list[dict] = []
    session = tools()

    answer = NeverRead(NO_TOOLS).answer(student(requests), session, "name of product 1")

    assert answer == FROM_MEMORY
    assert len(requests) == 1
    assert requests[0]["logit_bias"] == {"7": -100.0}
    # The prompt and the tools are those of any other episode.
    assert [tool["function"]["name"] for tool in requests[0]["tools"]] == [
        "check",
        "read_type",
        "search_fields",
    ]
    assert "API version: 3.22.4" in requests[0]["messages"][1]["content"]
    assert session.calls == []


@pytest.mark.parametrize(
    "version, trained_on, same",
    [
        ("3.20.119", "3.20", True),
        ("3.20.0", "3.20.119", True),
        ("3.21.0", "3.20", False),
        ("3.2.0", "3.20", False),
        ("3.20.1", None, False),
    ],
)
def test_patch_versions_are_the_release_the_model_knows(version, trained_on, same):
    assert same_release(version_signal(version, trained_on=trained_on)) is same


def test_the_version_rule_answers_from_memory_on_the_known_release():
    requests: list[dict] = []
    session = tools("3.20.119")

    answer = ReadOnNewVersion(NO_TOOLS).answer(student(requests), session, "name of product 1")

    assert answer == FROM_MEMORY
    assert "logit_bias" in requests[0]
    assert session.calls == []


def test_the_version_rule_lets_the_model_read_on_another_release():
    requests: list[dict] = []
    session = tools("3.22.4")
    model = student(requests, READS_THEN_ANSWERS)

    answer = ReadOnNewVersion(NO_TOOLS).answer(model, session, "name of product 1")

    assert answer == REPAIRED
    assert all("logit_bias" not in request for request in requests)
    assert [made.tool for made in session.calls] == ["read_type"]


def test_retry_gives_a_query_that_passes_the_check_without_asking_again():
    requests: list[dict] = []
    schema = build_schema("type Query { product(id: ID!): Product } type Product { name: String }")
    session = SchemaTools(schema, version_signal("3.22.4", trained_on="3.20"))

    answer = RetryOnRejection(NO_TOOLS).answer(student(requests), session, "name of product 1")

    assert answer == FROM_MEMORY
    assert len(requests) == 1
    # The check is made by the rule and charged to the episode.
    assert [(made.tool, made.argument) for made in session.calls] == [("check", FROM_MEMORY)]


def test_retry_shows_the_model_the_rejection_and_lets_it_read():
    requests: list[dict] = []
    session = tools()
    model = student(requests, READS_THEN_ANSWERS)

    answer = RetryOnRejection(NO_TOOLS).answer(model, session, "name of product 1")

    assert answer == REPAIRED
    assert [made.tool for made in session.calls] == ["check", "read_type"]
    assert "logit_bias" in requests[0]
    assert "logit_bias" not in requests[1]
    # The model goes on from its own query, checked, and the errors of the check.
    checked, verdict = requests[1]["messages"][2:4]
    arguments = json.loads(checked["tool_calls"][0]["function"]["arguments"])
    assert checked["tool_calls"][0]["function"]["name"] == "check"
    assert arguments == {"query": FROM_MEMORY}
    assert verdict["role"] == "tool"
    assert verdict["tool_call_id"] == checked["tool_calls"][0]["id"]
    assert "Cannot query field 'name' on type 'Product'" in verdict["content"]


def test_retry_does_not_check_an_abstention():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "UNAVAILABLE"}}]})

    model = Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))
    session = tools()

    assert RetryOnRejection(NO_TOOLS).answer(model, session, "downloads") == "UNAVAILABLE"
    assert session.calls == []


def test_the_oracle_reads_exactly_when_the_request_was_touched():
    rule = ReadIfTouched(NO_TOOLS, lambda question: question == "name of product 1")

    requests: list[dict] = []
    session = tools()
    model = student(requests, READS_THEN_ANSWERS)
    assert rule.answer(model, session, "name of product 1") == REPAIRED
    assert [made.tool for made in session.calls] == ["read_type"]
    assert all("logit_bias" not in request for request in requests)

    requests = []
    session = tools()
    assert rule.answer(student(requests), session, "id of product 1") == FROM_MEMORY
    assert session.calls == []
    assert "logit_bias" in requests[0]
