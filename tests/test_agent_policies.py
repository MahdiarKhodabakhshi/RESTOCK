import json

import httpx
from graphql import build_schema

from restock.agent.model import Student
from restock.agent.policies import Agent, AlwaysRead, MemorisedOnly
from restock.agent.signal import version_signal
from restock.agent.tools import SchemaTools

SCHEMA = build_schema("""
type Query {
  product(id: ID!): Product
  order(id: ID!): Order
}

type Product { id: ID!, name: String! }
type Order { id: ID!, number: String! }
""")


def tools() -> SchemaTools:
    return SchemaTools(SCHEMA, version_signal("3.20"))


def test_always_read_searches_keywords_and_reads_matching_types():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{ product(id: "1") { name } }'}}]},
        )

    student = Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))
    session = tools()
    query = AlwaysRead().answer(student, session, "Show the product name")
    assert query is not None
    assert session.read_tokens > 0
    assert "type Product" in seen[0]
    assert "type Order" not in seen[0]


def test_always_read_pulls_in_field_argument_input_types():
    schema = build_schema("""
    type Query {
      appExtensions(filter: AppExtensionFilterInput, first: Int): [AppExtension!]!
    }
    input AppExtensionFilterInput { mountName: [String!] }
    type AppExtension { label: String!, url: String! }
    """)
    session = SchemaTools(schema, version_signal("3.23"))
    texts = AlwaysRead().schema_for(session, "List app extensions mounted on product details")
    joined = "\n".join(texts)
    assert "input AppExtensionFilterInput" in joined
    assert "mountName" in joined


def test_memorised_prompt_contains_no_schema_sdl():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"][-1]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "{ __typename }"}}]})

    student = Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))
    MemorisedOnly().answer(student, tools(), "Show the product name")
    assert "type Product" not in seen[0]
    assert "Show the product name" in seen[0]


def tool_call(name: str, arguments, call_id: str = "c1") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def scripted_student(replies: list[dict], requests: list[dict] | None = None) -> Student:
    """A model that gives ``replies`` in turn and notes what it was sent."""
    responses = iter(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": next(responses)}]})

    return Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))


def test_agent_answers_directly_when_the_model_calls_no_tool():
    requests: list[dict] = []
    student = scripted_student(
        [{"role": "assistant", "content": '{ product(id: "1") { id } }'}], requests
    )
    session = SchemaTools(SCHEMA, version_signal("3.23.50", trained_on="3.20"))

    query = Agent().answer(student, session, "product id")

    assert query == '{ product(id: "1") { id } }'
    assert session.calls == []
    sent = requests[0]
    assert [tool["function"]["name"] for tool in sent["tools"]] == [
        "search_fields",
        "read_type",
        "check",
    ]
    prompt = sent["messages"][-1]["content"]
    assert prompt.startswith(
        "API version: 3.23.50\nWhat you know of the API is from version 3.20.\n\n"
        "Request: product id\n"
    )
    assert "UNAVAILABLE" in prompt
    # The list of changes between the versions is not given away.
    assert "breaking changes" not in prompt


def test_agent_runs_the_tools_the_model_calls_and_shows_it_the_results():
    requests: list[dict] = []
    replies = [
        {
            "content": "",
            "tool_calls": [tool_call("search_fields", json.dumps({"text": "product"}))],
        },
        {
            "content": "",
            "tool_calls": [
                tool_call("read_type", {"name": "Product"}, "c2"),
                tool_call("check", {"query": "{ product(id: 1) { nam } }"}, "c3"),
            ],
        },
        {"content": '{ product(id: "1") { name } }'},
    ]
    session = tools()

    query = Agent().answer(scripted_student(replies, requests), session, "product name")

    assert query == '{ product(id: "1") { name } }'
    assert [(call.tool, call.argument) for call in session.calls] == [
        ("search_fields", "product"),
        ("read_type", "Product"),
        ("check", "{ product(id: 1) { nam } }"),
    ]
    last = requests[-1]["messages"]
    assert [message["role"] for message in last] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "tool",
    ]  # fmt: skip
    assert "Query.product: Product" in last[3]["content"]
    assert last[5] == {
        "role": "tool",
        "tool_call_id": "c2",
        "content": "type Product {\n  id: ID!\n  name: String!\n}",
    }
    assert "Did you mean 'name'?" in last[6]["content"]


def test_agent_can_say_that_the_data_is_unavailable():
    student = scripted_student([{"content": "UNAVAILABLE"}])
    assert Agent().answer(student, tools(), "digital downloads") == "UNAVAILABLE"


def test_agent_tells_the_model_about_an_unknown_tool_or_bad_arguments():
    requests: list[dict] = []
    replies = [
        {"content": "", "tool_calls": [tool_call("run_query", "{}")]},
        {"content": "", "tool_calls": [tool_call("read_type", "not json")]},
        {"content": "{ order(id: 1) { number } }"},
    ]
    session = tools()

    Agent().answer(scripted_student(replies, requests), session, "order number")

    results = [m["content"] for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert results == ["Unknown tool: run_query", "Type not found: "]
    assert session.read_tokens > 0


def test_agent_gives_up_when_the_model_never_answers():
    replies = [{"content": "", "tool_calls": [tool_call("read_type", {"name": "Order"})]}] * 3
    session = tools()

    assert Agent(max_turns=3).answer(scripted_student(replies), session, "order") is None
    assert len(session.calls) == 3


def test_agent_prompt_without_a_trained_version():
    from restock.agent.prompt import agent_prompt

    prompt = agent_prompt(version="3.20.119", trained_on=None, question="Name of the shop?")

    assert prompt.startswith("API version: 3.20.119\n\nRequest: Name of the shop?\n")
    assert "starts with { and ends with }" in prompt
