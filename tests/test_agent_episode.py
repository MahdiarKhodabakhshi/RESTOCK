import json

import httpx
import pytest
from graphql import build_schema

from restock.agent.episode import UNAVAILABLE, Reference, completion_query, run_episode
from restock.agent.model import Student
from restock.agent.policies import AlwaysRead, MemorisedOnly, Selective
from restock.agent.signal import version_signal
from restock.agent.tools import SchemaTools
from restock.saleor.client import SaleorClient

SCHEMA = build_schema("""
type Query {
  product(id: ID!): Product
  products(first: Int): [Product!]!
}

type Product {
  id: ID!
  name: String!
  slug: String
}
""")

QUERY = "{ products(first: 2) { id name } }"
DATA = {"products": [{"id": "1", "name": "Mug"}, {"id": "2", "name": "Cap"}]}
ANSWER = Reference(DATA)
REMOVED = Reference(unavailable=True)


def student_returning(text: str, *, tool_calls: list | None = None) -> Student:
    def handler(request: httpx.Request) -> httpx.Response:
        message = {"role": "assistant", "content": text}
        if tool_calls is not None:
            message["tool_calls"] = tool_calls
            message["content"] = ""
        usage = {"prompt_tokens": 40, "completion_tokens": 9}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})

    return Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))


def saleor_returning(data) -> SaleorClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": data})

    return SaleorClient("http://saleor.test/", transport=httpx.MockTransport(handler))


def tools() -> SchemaTools:
    return SchemaTools(SCHEMA, version_signal("3.20.0", trained_on="3.20.0"))


def test_memorised_episode_scores_a_correct_query_with_no_reads():
    student = student_returning(f"```graphql\n{QUERY}\n```")
    result = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(DATA), "list products", ANSWER
    )
    assert result.correct
    assert result.read_tokens == 0
    assert result.reward == 1.0
    assert result.query == QUERY


def test_always_read_charges_schema_lookups_before_answering():
    student = student_returning(f"```graphql\n{QUERY}\n```")
    session = tools()
    result = run_episode(
        AlwaysRead(),
        student,
        session,
        saleor_returning(DATA),
        "list product names",
        ANSWER,
    )
    assert result.correct
    assert result.read_tokens > 0
    assert result.reward < 1.0


def test_selective_runs_tool_calls_then_returns_a_query():
    calls = [
        {
            "id": "1",
            "type": "function",
            "function": {"name": "read_type", "arguments": json.dumps({"name": "Product"})},
        }
    ]
    responses = iter(
        [
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "assistant", "content": f"```graphql\n{QUERY}\n```"},
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": next(responses)}]})

    student = Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))
    session = tools()
    result = run_episode(
        Selective(), student, session, saleor_returning(DATA), "list products", ANSWER
    )
    assert result.correct
    assert result.read_tokens > 0
    assert result.turns == 2
    assert [(call.tool, call.argument) for call in result.tool_calls] == [("read_type", "Product")]
    assert result.tool_calls[0].tokens == result.read_tokens
    # The transcript is the whole conversation: request, tool call, tool result, answer.
    assert [message["role"] for message in result.transcript] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert "type Product" in result.transcript[3]["content"]


def test_wrong_execution_result_scores_zero():
    student = student_returning(QUERY)
    result = run_episode(
        MemorisedOnly(),
        student,
        tools(),
        saleor_returning({"products": []}),
        "list products",
        ANSWER,
    )
    assert not result.correct
    assert result.reward == 0.0


def test_missing_query_scores_zero():
    student = student_returning("I do not know")
    result = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(DATA), "list products", ANSWER
    )
    assert result.query is None
    assert not result.correct


def test_the_same_values_under_other_keys_are_correct_but_not_exact():
    student = student_returning("{ items: products(first: 2) { key: id title: name } }")
    renamed = {"items": [{"key": "1", "title": "Mug"}, {"key": "2", "title": "Cap"}]}

    result = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(renamed), "list products", ANSWER
    )

    assert result.correct
    assert result.match == "values"
    assert result.reward == 1.0


def test_abstaining_is_correct_only_when_the_feature_was_removed():
    student = student_returning("UNAVAILABLE")

    removed = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(DATA), "list products", REMOVED
    )
    answerable = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(DATA), "list products", ANSWER
    )

    assert removed.abstained and removed.correct and removed.reward == 1.0
    assert removed.query is None
    assert answerable.abstained and not answerable.correct
    assert answerable.error == "abstained on an answerable request"


def test_a_query_for_a_removed_feature_is_wrong_even_if_it_runs():
    student = student_returning(QUERY)

    result = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(DATA), "list products", REMOVED
    )

    assert not result.correct
    assert result.query == QUERY
    assert result.error == "answered a removed feature"


def test_a_rejected_query_keeps_the_server_message():
    def handler(request: httpx.Request) -> httpx.Response:
        errors = [{"message": 'Cannot query field "mount" on type "AppExtension".'}]
        return httpx.Response(200, json={"errors": errors})

    client = SaleorClient("http://saleor.test/", transport=httpx.MockTransport(handler))
    result = run_episode(
        MemorisedOnly(), student_returning(QUERY), tools(), client, "list products", REMOVED
    )

    assert not result.correct
    assert result.error == 'Cannot query field "mount" on type "AppExtension".'


def test_completion_query_reads_a_query_or_an_abstention():
    assert (
        completion_query({"content": "```graphql\n{ shop { name } }\n```"}) == "{ shop { name } }"
    )
    assert completion_query({"content": "query { shop { name } }"}) == "query { shop { name } }"
    assert completion_query({"content": " unavailable. "}) == UNAVAILABLE
    assert completion_query({"content": "`UNAVAILABLE`"}) == UNAVAILABLE
    assert completion_query({"content": "The field is unavailable, sorry"}) is None
    assert completion_query({"content": ""}) is None
    assert completion_query({}) is None


def test_media_urls_do_not_depend_on_the_port_of_the_release():
    reference = Reference({"product": {"thumbnail": "http://saleor.local/thumbnail/P1/64/"}})
    served = {"product": {"thumbnail": "http://127.0.0.1:8023/thumbnail/P1/64/"}}
    student = student_returning('{ product(id: "P1") { thumbnail } }')

    result = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(served), "thumbnail of P1", reference
    )

    assert result.correct
    assert result.answer == reference.answer


def test_an_episode_keeps_what_the_model_was_sent_and_what_it_cost():
    student = student_returning(QUERY)

    result = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(DATA), "list products", ANSWER
    )

    assert result.turns == 1
    assert (result.prompt_tokens, result.completion_tokens) == (40, 9)
    assert result.tool_calls == ()
    assert result.seconds >= 0
    assert [message["role"] for message in result.transcript] == ["system", "user", "assistant"]
    assert "list products" in result.transcript[1]["content"]
    assert result.transcript[2]["content"] == QUERY


def test_a_failing_model_leaves_an_empty_transcript():
    transport = httpx.MockTransport(lambda request: httpx.Response(500, text="out of memory"))
    student = Student(["http://student.test/v1"], transport=transport)

    result = run_episode(
        MemorisedOnly(), student, tools(), saleor_returning(DATA), "list products", ANSWER
    )

    assert not result.correct
    assert "student.test" in result.error
    assert result.turns == 0
    assert result.transcript == ()


def test_another_way_to_removed_data_is_as_good_as_abstaining():
    # The release dropped the field the task was written with, the store still holds the values.
    removed = Reference(DATA, unavailable=True)

    found = run_episode(
        MemorisedOnly(), student_returning(QUERY), tools(), saleor_returning(DATA), "q", removed
    )
    abstained = run_episode(
        MemorisedOnly(),
        student_returning("UNAVAILABLE"),
        tools(),
        saleor_returning(DATA),
        "q",
        removed,
    )
    other = run_episode(
        MemorisedOnly(),
        student_returning(QUERY),
        tools(),
        saleor_returning({"products": []}),
        "q",
        removed,
    )

    assert found.correct and not found.abstained
    assert abstained.correct and abstained.abstained
    assert not other.correct and other.error == "answered a removed feature"


def test_every_tool_call_is_charged_on_top_of_what_it_returned():
    from restock.reward import RewardConfig

    calls = [
        {
            "id": "1",
            "type": "function",
            "function": {"name": "read_type", "arguments": json.dumps({"name": "Product"})},
        }
    ]
    replies = [
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "assistant", "content": QUERY},
    ]

    def episode(config: RewardConfig):
        responses = iter(replies)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": next(responses)}]})

        student = Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))
        return run_episode(
            Selective(), student, tools(), saleor_returning(DATA), "q", ANSWER, config=config
        )

    free = episode(RewardConfig(read_budget=1000, cost_weight=0.5, call_tokens=0))
    charged = episode(RewardConfig(read_budget=1000, cost_weight=0.5, call_tokens=100))

    assert free.read_tokens == charged.read_tokens
    assert free.reward == 1 - 0.5 * free.read_tokens / 1000
    assert charged.reward == pytest.approx(free.reward - 0.5 * 100 / 1000)
