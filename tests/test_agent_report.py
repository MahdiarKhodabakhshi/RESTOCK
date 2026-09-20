from random import Random

import pytest

from restock.agent.report import compare, grouped, interval, mcnemar, summarise
from restock.agent.runs import Run

META = {
    "policy": "memorised",
    "model": "student",
    "release": "3.23",
    "served": "3.23.50",
    "tasks": "test.jsonl",
    "tasks_sha256": "0123456789abcdef" * 4,
    "tokenizer": "Qwen/Qwen3-8B",
}


def episode(task: str, group: str, correct: bool, *, exact: bool | None = None, read: int = 0):
    exact = correct if exact is None else exact
    return {
        "task": task,
        "group": group,
        "correct": correct,
        "match": "exact" if exact else "values" if correct else "none",
        "read_tokens": read,
        "prompt_tokens": 200,
        "turns": 1,
    }


def run(*episodes, **meta) -> Run:
    return Run({**META, **meta}, list(episodes))


def test_interval_of_a_constant_is_that_constant():
    assert interval([1.0] * 50, 200, Random(0)) == (1.0, 1.0)
    assert interval([], 200, Random(0)) == (0.0, 0.0)


def test_interval_brackets_the_mean_and_narrows_with_more_data():
    small = [1.0] * 14 + [0.0] * 6
    large = small * 50

    low, high = interval(small, 1000, Random(0))
    assert low < 0.7 < high
    assert low > 0.4 and high < 0.95

    narrow_low, narrow_high = interval(large, 1000, Random(0))
    assert (narrow_high - narrow_low) < (high - low) / 4
    assert narrow_low < 0.7 < narrow_high


def test_interval_depends_only_on_the_seed():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    assert interval(values, 500, Random(3)) == interval(values, 500, Random(3))


@pytest.mark.parametrize(
    ("only_first", "only_second", "expected"),
    [(0, 0, 1.0), (5, 5, 1.0), (0, 5, 0.0625), (5, 0, 0.0625), (1, 9, 0.0215), (0, 10, 0.00195)],
)
def test_mcnemar(only_first, only_second, expected):
    assert mcnemar(only_first, only_second) == pytest.approx(expected, abs=1e-4)


def test_groups_come_in_report_order_and_end_with_all_tasks():
    episodes = [
        episode("t1", "untouched", True),
        episode("t2", "changed", False),
        episode("t3", "removed", False),
        episode("t4", "untouched", False),
    ]
    assert [(name, len(rows)) for name, rows in grouped(episodes)] == [
        ("changed", 1),
        ("removed", 1),
        ("untouched", 2),
        ("all", 4),
    ]


def test_summarise_reports_each_group_and_the_total():
    episodes = [episode(f"u{n}", "untouched", n < 8, exact=n < 6, read=100) for n in range(10)]
    episodes += [episode(f"c{n}", "changed", False, read=400) for n in range(5)]

    lines = summarise(run(*episodes))

    assert lines[0] == (
        "policy=memorised  model=student  release=3.23.50  tasks=test.jsonl  "
        "sha256=0123456789ab  tokenizer=Qwen/Qwen3-8B"
    )
    assert lines[2].split() == [
        "group", "n", "correct", "95%", "interval", "exact", "read", "prompt", "turns",
    ]  # fmt: skip
    changed, untouched, total = (line.split() for line in lines[3:])
    assert changed == ["changed", "5", "0.000", "[0.000,", "0.000]", "0.000", "400", "200", "1.00"]
    assert untouched[:3] == ["untouched", "10", "0.800"]
    assert untouched[5:] == ["0.600", "100", "200", "1.00"]
    assert total[:3] == ["all", "15", "0.533"]
    assert total[6] == "200"


def test_compare_pairs_the_runs_by_task():
    first = run(
        episode("t1", "changed", False),
        episode("t2", "changed", False),
        episode("t3", "changed", True),
        episode("t4", "untouched", True),
        episode("t5", "untouched", True),
        episode("only-in-first", "untouched", True),
    )
    second = run(
        episode("t5", "untouched", True),
        episode("t4", "untouched", False),
        episode("t3", "changed", True),
        episode("t2", "changed", True),
        episode("t1", "changed", True),
        episode("only-in-second", "changed", True),
        policy="restock",
    )

    lines = compare(first, second)

    assert lines[0].startswith("first:  policy=memorised")
    assert lines[1].startswith("second: policy=restock")
    assert lines[2] == "tasks in both: 5"
    changed, untouched, total = (line.split() for line in lines[5:])
    assert changed[:5] == ["changed", "3", "0.333", "1.000", "+0.667"]
    assert changed[-3:] == ["0", "2", "0.500"]
    assert untouched[:5] == ["untouched", "2", "1.000", "0.500", "-0.500"]
    assert untouched[-3:] == ["1", "0", "1.000"]
    assert total[:5] == ["all", "5", "0.600", "0.800", "+0.200"]
    assert total[-3:] == ["1", "2", "1.000"]
