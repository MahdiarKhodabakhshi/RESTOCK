"""The episode as a reinforcement-learning trainer drives it.

``Rollout`` has the shape TRL's ``GRPOTrainer`` expects of an environment: the
trainer calls ``reset`` with a row of the dataset, offers every public method
to the model as a tool, and runs the tool calls the model makes. What the
methods do is what ``restock.agent.policies.Agent`` does in evaluation: the
same prompt, the same ``SchemaTools``, the same store behind the same world and
the same judge. A policy is therefore trained on exactly the episode it is
later scored on.

Nothing here imports the trainer, so the class can be tested without a GPU.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from random import Random
from typing import Any

from restock.agent.episode import Reference, Verdict, completion_query, judge
from restock.agent.prompt import SYSTEM, agent_prompt
from restock.agent.signal import version_signal
from restock.agent.tokens import TokenCounter, count_tokens
from restock.agent.tools import SchemaTools
from restock.agent.world import Release, World, sample_world, unchanged
from restock.reward import Match, RewardConfig, cost, reward
from restock.saleor.client import SaleorClient
from restock.tasks.task import Task

THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
LOGGED_CHARS = 400

Log = Callable[[dict[str, Any]], None]


@dataclass
class Setup:
    """What every rollout of a training run shares."""

    tasks: dict[str, Task]
    client: SaleorClient
    world_of: Callable[[Task, int], World]
    """The API a task is asked on, for a seed. Rollouts of one row get the same world."""
    trained_on: str | None = None
    counter: TokenCounter = count_tokens
    config: RewardConfig = field(default_factory=RewardConfig)
    max_calls: int = 6
    log: Log | None = None
    """Receives one record per scored rollout."""


class Rollout:
    """One episode of one task in one world.

    Public methods other than ``reset`` are the tools of the model. Their
    docstrings are what the model is shown, and they have to say what
    ``restock.agent.prompt.TOOL_SPECS`` says. They carry no return annotation
    because the trainer would add it to the description of the tool, which an
    OpenAI-compatible server has no field for.
    """

    def __init__(self, setup: Setup):
        self._setup = setup
        self._task: Task | None = None
        self._world: World | None = None
        self._tools: SchemaTools | None = None
        self._reference = Reference()

    def reset(self, **row: Any) -> str:
        """Start the episode of a dataset row and return the request the model sees."""
        setup = self._setup
        self._task = setup.tasks[row["task_id"]]
        self._world = setup.world_of(self._task, int(row["world_seed"]))
        self._reference = self._world.reference(self._task, Reference(self._task.answer))
        self._tools = SchemaTools(
            self._world.schema,
            version_signal(self._world.version, trained_on=setup.trained_on),
            count_tokens=setup.counter,
            max_calls=setup.max_calls,
        )
        return agent_prompt(
            version=self._world.version, trained_on=setup.trained_on, question=self._task.question
        )

    def search_fields(self, text: str):
        """Find fields of the API whose type or field name contains a text. Gives up to 40 matches, one per line, as Type.field: ReturnType.

        Args:
            text: Part of a name, for example checkout.
        """  # noqa: E501 - the first line is the description the model reads
        return self._tools.search_fields(str(text)).text

    def read_type(self, name: str):
        """Show the definition of one type of the API on this version: its fields with their arguments and types.

        Args:
            name: Name of the type, for example Product.
        """  # noqa: E501
        return self._tools.read_type(str(name)).text

    def check(self, query: str):
        """Say whether a GraphQL query is valid on this version of the API, without running it. Gives Valid. or the errors, which name what is wrong.

        Args:
            query: The query to validate.
        """  # noqa: E501
        return self._tools.check(str(query)).text

    def _score(self, text: str, messages: list[dict[str, Any]] | None = None) -> float:
        """Judge the final message of the model and return the reward of the episode.

        ``messages`` is what the rollout produced after the request, for the log.
        """
        setup = self._setup
        answer = completion_query({"content": THINKING.sub("", text or "").strip()})
        try:
            verdict = judge(answer, self._world.api(setup.client), self._reference)
        except Exception as error:  # noqa: BLE001 - one bad rollout must not stop a run
            verdict = Verdict(None, error=str(error))
        correct = verdict.match is not Match.NONE
        charged = cost(self._tools.read_tokens, len(self._tools.calls), setup.config)
        value = reward(correct, charged, setup.config)
        if setup.log is not None:
            setup.log(
                {
                    "task": self._task.id,
                    "version": self._world.version,
                    "touch": self._world.touch(self._task),
                    "calls": [
                        [call.tool, call.argument, call.tokens] for call in self._tools.calls
                    ],
                    "read_tokens": self._tools.read_tokens,
                    "query": verdict.query,
                    "abstained": verdict.abstained,
                    "match": str(verdict.match),
                    "error": verdict.error,
                    "reward": value,
                    "messages": [_shortened(message) for message in messages or []],
                }
            )
        return value


def rewards(completions: list[Any], environments: list[Rollout], **_: Any) -> list[float]:
    """Reward function for the trainer: score each rollout by its last message."""
    return [
        environment._score(
            final_text(completion), completion if isinstance(completion, list) else None
        )
        for completion, environment in zip(completions, environments, strict=True)
    ]


def final_text(completion: Any) -> str:
    """The last thing the model said in a rollout."""
    if isinstance(completion, str):
        return completion
    for message in reversed(completion or []):
        if message.get("role", "assistant") == "assistant":
            return message.get("content") or ""
    return ""


def _shortened(message: dict[str, Any]) -> dict[str, Any]:
    """A message for the log: tool results are cut, since the calls say what was read."""
    content = message.get("content")
    if message.get("role") == "tool" and isinstance(content, str) and len(content) > LOGGED_CHARS:
        return {**message, "content": content[:LOGGED_CHARS] + "..."}
    return message


def rows(tasks: list[Task], *, seed: int = 0) -> list[dict[str, Any]]:
    """Dataset rows: one per task, with the seed that decides the world it is asked in."""
    rng = Random(seed)
    # The request is filled in by ``Rollout.reset``, which knows the world.
    opening = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ""}]
    return [
        {"prompt": opening, "task_id": task.id, "world_seed": rng.randrange(2**31)}
        for task in tasks
    ]


def drifting(release: Release, *, changed: float = 0.5, on_task: float = 0.5) -> Callable:
    """A simple distribution over worlds for a training run.

    With probability ``changed`` the task is asked on a later version, in which
    a handful of fields are renamed or removed. In a share ``on_task`` of those
    versions one or two of the changes fall on fields the task uses. Otherwise
    the task is asked on the release the model knows.
    """

    def world_of(task: Task, seed: int) -> World:
        rng = Random(seed)
        if rng.random() >= changed:
            return unchanged(release)
        major, minor = release.version.split(".")[:2]
        version = f"{major}.{int(minor) + rng.randint(1, 12)}.{rng.randrange(60)}"
        touches = rng.random() < on_task
        removal = touches and rng.random() < 0.25
        return sample_world(
            release,
            rng,
            version=version,
            renames=rng.randint(0, 6),
            removals=rng.randint(0, 2),
            task=task,
            renames_on_task=0 if removal or not touches else rng.randint(1, 2),
            removals_on_task=1 if removal else 0,
        )

    return world_of
