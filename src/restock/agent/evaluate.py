"""Run a policy over a task set."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from graphql import GraphQLSchema

from restock.agent.episode import DEFAULT_REWARD, Policy, Reference, run_episode
from restock.agent.model import Student
from restock.agent.runs import episode_record
from restock.agent.signal import version_signal
from restock.agent.tokens import TokenCounter, count_tokens
from restock.agent.tools import SchemaTools
from restock.reward import RewardConfig
from restock.saleor.client import SaleorClient
from restock.schema.diff import Change
from restock.tasks.task import Task

Log = Callable[[str], None]


def reference(task: Task, release: str, *, base: str) -> Reference | None:
    """What counts as correct for ``task`` on ``release``, or ``None`` if nothing is known.

    ``base`` is the release the tasks were written on. On any other release the
    task has to have been settled there (``restock tasks port``): its answer is
    the same, it is the answer of a ported query, or the data is gone.
    """
    if release == base:
        return Reference(task.answer)
    later = task.later.get(release)
    if later is None:
        return None
    if later.status in ("same", "ported"):
        return Reference(task.answer if later.answer is None else later.answer)
    if later.status == "gone":
        return Reference(task.answer, unavailable=True)
    return None


def task_group(task: Task, reference: Reference) -> str:
    """One of ``restock.agent.runs.GROUPS``."""
    if reference.unavailable:
        return "removed"
    if task.broken:
        return "changed"
    if task.deprecated:
        return "deprecated"
    return "untouched"


def evaluate(
    policy: Policy,
    student: Student,
    schema: GraphQLSchema,
    client: SaleorClient,
    tasks: Iterable[Task],
    *,
    release: str,
    base: str,
    trained_on: str | None = None,
    changes: Iterable[Change] = (),
    signal_version: str | None = None,
    config: RewardConfig = DEFAULT_REWARD,
    counter: TokenCounter = count_tokens,
    workers: int = 1,
    log: Log | None = None,
) -> list[dict[str, Any]]:
    """Run one episode per task that has a reference on ``release``.

    Returns the episode records in the order of ``tasks``. ``release`` is the
    key used in ``task.later`` (for example ``3.23``); ``signal_version`` is
    what the prompt shows and defaults to it.
    """
    signal = version_signal(signal_version or release, trained_on=trained_on, changes=changes)
    scored = [
        (task, expected)
        for task in tasks
        if (expected := reference(task, release, base=base)) is not None
    ]

    def episode(item: tuple[Task, Reference]) -> dict[str, Any]:
        task, expected = item
        tools = SchemaTools(schema, signal, count_tokens=counter)
        result = run_episode(policy, student, tools, client, task.question, expected, config=config)
        return episode_record(task, task_group(task, expected), expected, result)

    records = []
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for record in pool.map(episode, scored):
            records.append(record)
            if log is not None:
                mark = "ok" if record["correct"] else "fail"
                log(
                    f"{record['task']}  {record['group']:<10} {mark:<4}  "
                    f"read={record['read_tokens']}  turns={record['turns']}"
                )
    return records
