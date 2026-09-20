import json

import pytest

from restock.agent.episode import EpisodeResult, Reference
from restock.agent.runs import Run, episode_record, file_hash, read_run, write_run
from restock.agent.tools import ToolCall
from restock.reward import Match
from restock.tasks.focus import Focus
from restock.tasks.task import Task

TASK = Task(
    id="a1b2",
    question="Name of the shop?",
    query="{ shop { name } }",
    answer={"shop": {"name": "Zoë"}},
    focus=Focus("shop", ("Shop",)),
    coordinates=["Query.shop", "Shop.name"],
)


def result(**fields) -> EpisodeResult:
    defaults = dict(
        policy="memorised",
        question=TASK.question,
        query="{ shop { title: name } }",
        read_tokens=120,
        correct=True,
        reward=0.99,
        answer={"shop": {"title": "Zoë"}},
        match=Match.VALUES,
        turns=2,
        prompt_tokens=300,
        completion_tokens=12,
        tool_calls=(ToolCall("read_type", "Shop", 120),),
        seconds=1.23456,
        transcript=({"role": "user", "content": "Name of the shop?"},),
    )
    return EpisodeResult(**{**defaults, **fields})


def test_a_record_holds_the_score_the_cost_and_the_conversation():
    record = episode_record(TASK, "untouched", Reference(TASK.answer), result())

    assert record == {
        "task": "a1b2",
        "group": "untouched",
        "reference": "answer",
        "query": "{ shop { title: name } }",
        "abstained": False,
        "match": "values",
        "correct": True,
        "reward": 0.99,
        "error": None,
        "read_tokens": 120,
        "prompt_tokens": 300,
        "completion_tokens": 12,
        "turns": 2,
        "tool_calls": [{"tool": "read_type", "argument": "Shop", "tokens": 120}],
        "seconds": 1.235,
        "answer": {"shop": {"title": "Zoë"}},
        "answer_bytes": 26,
        "transcript": [{"role": "user", "content": "Name of the shop?"}],
    }


def test_a_record_of_an_abstention():
    abstained = result(query=None, answer=None, abstained=True, match=Match.EXACT)
    record = episode_record(TASK, "removed", Reference(unavailable=True), abstained)

    assert record["reference"] == "unavailable"
    assert record["abstained"] and record["correct"]
    assert (record["answer"], record["answer_bytes"]) == (None, 0)


def test_a_very_large_answer_is_left_out_but_its_size_is_kept():
    large = {"products": ["x" * 100] * 300}
    record = episode_record(TASK, "untouched", Reference(TASK.answer), result(answer=large))

    assert record["answer"] is None
    assert record["answer_bytes"] > 20_000


def test_a_run_survives_a_round_trip(tmp_path):
    record = episode_record(TASK, "untouched", Reference(TASK.answer), result())
    run = Run({"policy": "memorised", "release": "3.20"}, [record, {**record, "task": "c3d4"}])
    path = tmp_path / "runs" / "memorised_3.20.jsonl"

    write_run(path, run)

    assert read_run(path) == run
    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"meta": run.meta}
    assert len(lines) == 3
    assert "Zoë" in lines[1]


def test_a_file_that_is_not_a_run_is_refused(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text('{"id": "a1b2"}\n')

    with pytest.raises(ValueError, match="description of a run"):
        read_run(path)


def test_file_hash_changes_with_the_content(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_text("tasks\n")
    second.write_text("tasks\n")

    assert file_hash(first) == file_hash(second)
    assert len(file_hash(first)) == 64
    second.write_text("other tasks\n")
    assert file_hash(first) != file_hash(second)
