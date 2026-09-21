import json

import httpx
from graphql import build_schema

from restock.agent.episode import Reference
from restock.agent.evaluate import evaluate, reference, task_group
from restock.agent.model import Student
from restock.agent.policies import MemorisedOnly
from restock.saleor.client import SaleorClient
from restock.tasks.focus import Focus
from restock.tasks.task import Later, Task

SCHEMA = build_schema("type Query { shop: Shop } type Shop { name: String, city: String }")


def task(**kwargs) -> Task:
    defaults = dict(
        id="t1",
        question="q",
        query="{ shop { name } }",
        answer={"shop": {"name": "S"}},
        focus=Focus("shop", ("Shop",), ()),
        coordinates=["Query.shop", "Shop.name"],
    )
    defaults.update(kwargs)
    return Task(**defaults)


def test_on_the_base_release_the_reference_is_the_task_answer():
    settled = task(later={"3.20": Later("gone")})
    assert reference(task(), "3.20", base="3.20") == Reference({"shop": {"name": "S"}})
    assert reference(settled, "3.20", base="3.20") == Reference({"shop": {"name": "S"}})


def test_on_a_later_release_the_reference_follows_how_the_task_was_settled():
    settled = task(
        later={
            "3.21": Later("same", query="{ shop { name } }"),
            "3.22": Later("ported", query="{ shop { title } }", answer={"shop": {"title": "S"}}),
            "3.23": Later("gone"),
            "3.24": Later("unresolved"),
            "3.25": Later("weak", query="{ shop { name } }"),
            "3.26": Later("ported", query="{ shop { name: title } }"),
        }
    )

    assert reference(settled, "3.21", base="3.20") == Reference(settled.answer)
    assert reference(settled, "3.22", base="3.20") == Reference({"shop": {"title": "S"}})
    assert reference(settled, "3.23", base="3.20") == Reference(settled.answer, unavailable=True)
    assert reference(settled, "3.24", base="3.20") is None
    assert reference(settled, "3.25", base="3.20") is None
    assert reference(settled, "3.26", base="3.20") == Reference(settled.answer)


def test_a_task_that_was_never_settled_on_a_release_has_no_reference_there():
    # Its answer on the base release says nothing about another release.
    assert reference(task(), "3.23", base="3.20") is None


def test_task_group():
    answer = Reference({"shop": {"name": "S"}})
    assert task_group(task(broken=["Shop.name"], deprecated=["Shop.city"]), answer) == "changed"
    assert task_group(task(deprecated=["Shop.name"]), answer) == "deprecated"
    assert task_group(task(), answer) == "untouched"
    assert task_group(task(broken=["Shop.name"]), Reference(unavailable=True)) == "removed"


def student_echoing_the_request() -> Student:
    """Answers with the query that the request itself names after ``run:``."""

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        query = prompt.split("run:", 1)[1].split("\n", 1)[0].strip()
        usage = {"prompt_tokens": 50, "completion_tokens": 5}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": query}}], "usage": usage}
        )

    return Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))


def store() -> SaleorClient:
    def handler(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.content)["query"]
        if "city" in query:
            return httpx.Response(200, json={"errors": [{"message": "Cannot query field city"}]})
        return httpx.Response(200, json={"data": {"shop": {"name": "S"}}})

    return SaleorClient("http://saleor.test/", transport=httpx.MockTransport(handler))


def test_evaluate_scores_every_task_that_has_a_reference():
    tasks = [
        task(id="same", question="run: { shop { name } }", later={"3.23": Later("same")}),
        task(
            id="stale",
            question="run: { shop { city } }",
            broken=["Shop.city"],
            later={"3.23": Later("ported", query="{ shop { name } }")},
        ),
        task(
            id="removed-asked",
            question="run: { shop { city } }",
            broken=["Shop.city"],
            later={"3.23": Later("gone")},
        ),
        task(
            id="removed-abstained",
            question="run: UNAVAILABLE",
            broken=["Shop.city"],
            later={"3.23": Later("gone")},
        ),
        task(id="unresolved", question="run: { shop { name } }", later={"3.23": Later("weak")}),
        task(id="never-settled", question="run: { shop { name } }"),
    ]
    logged: list[str] = []

    episodes = evaluate(
        MemorisedOnly(),
        student_echoing_the_request(),
        SCHEMA,
        store(),
        tasks,
        release="3.23",
        base="3.20",
        log=logged.append,
    )

    assert [(e["task"], e["group"], e["correct"]) for e in episodes] == [
        ("same", "untouched", True),
        ("stale", "changed", False),
        ("removed-asked", "removed", False),
        ("removed-abstained", "removed", True),
    ]
    assert episodes[1]["error"] == "Cannot query field city"
    assert episodes[3]["abstained"] and episodes[3]["reference"] == "unavailable"
    assert all(e["turns"] == 1 and e["prompt_tokens"] == 50 for e in episodes)
    assert len(logged) == 4
    assert logged[0].split() == ["same", "untouched", "ok", "read=0", "turns=1"]


def test_episodes_run_at_once_come_back_in_task_order():
    tasks = [task(id=f"t{n}", question="run: { shop { name } }") for n in range(40)]

    episodes = evaluate(
        MemorisedOnly(),
        student_echoing_the_request(),
        SCHEMA,
        store(),
        tasks,
        release="3.20",
        base="3.20",
        workers=8,
    )

    assert [e["task"] for e in episodes] == [f"t{n}" for n in range(40)]
    assert all(e["correct"] for e in episodes)


def test_the_counter_prices_what_a_policy_reads():
    from restock.agent.policies import AlwaysRead

    tasks = [task(question="shop name please run: { shop { name } }")]
    common = dict(release="3.20", base="3.20")

    approximate = evaluate(
        AlwaysRead(), student_echoing_the_request(), SCHEMA, store(), tasks, **common
    )
    by_character = evaluate(
        AlwaysRead(), student_echoing_the_request(), SCHEMA, store(), tasks, counter=len, **common
    )

    assert 0 < approximate[0]["read_tokens"] < by_character[0]["read_tokens"]
    assert approximate[0]["tool_calls"][0]["tool"] == "search_fields"
