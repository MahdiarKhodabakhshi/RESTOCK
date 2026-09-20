"""One episode: a policy answers a request, the store runs the query, the reward scores it."""

import time
from dataclasses import dataclass
from typing import Any, Protocol

from restock.agent.model import Session, Student
from restock.agent.prompt import parse_query
from restock.agent.tools import SchemaTools, ToolCall
from restock.reward import Match, RewardConfig, grade, reward
from restock.saleor.client import SaleorClient, SaleorError
from restock.tasks.check import stable

DEFAULT_REWARD = RewardConfig()

UNAVAILABLE = "UNAVAILABLE"
"""What a policy answers when the API does not offer what the request asks for."""


@dataclass(frozen=True)
class Reference:
    """What a correct answer to a task is on one release."""

    answer: Any = None
    """The data a correct query returns."""
    unavailable: bool = False
    """The release removed what the request needs; the correct answer is to say so."""


class Policy(Protocol):
    """How a baseline turns a question into a GraphQL query."""

    name: str

    def answer(self, student: Student | Session, tools: SchemaTools, question: str) -> str | None:
        """Return a query, ``UNAVAILABLE``, or ``None`` if the model produced nothing usable."""


@dataclass(frozen=True)
class EpisodeResult:
    policy: str
    question: str
    query: str | None
    read_tokens: int
    correct: bool
    reward: float
    answer: Any = None
    error: str | None = None
    match: Match = Match.NONE
    abstained: bool = False
    """The policy answered ``UNAVAILABLE``."""
    turns: int = 0
    """Calls to the model."""
    prompt_tokens: int = 0
    """Tokens sent to the model over all turns, as the server counted them."""
    completion_tokens: int = 0
    tool_calls: tuple[ToolCall, ...] = ()
    seconds: float = 0.0
    """Wall time of the episode, the store included."""
    transcript: tuple[dict[str, Any], ...] = ()
    """The conversation with the model, its last reply included."""


def run_episode(
    policy: Policy,
    student: Student,
    tools: SchemaTools,
    client: SaleorClient,
    question: str,
    reference: Reference,
    *,
    config: RewardConfig = DEFAULT_REWARD,
) -> EpisodeResult:
    """Ask the policy for an answer, execute it and score the episode."""
    started = time.monotonic()
    session = Session(student)

    def result(query: str | None, **fields: Any) -> EpisodeResult:
        match = fields.get("match", Match.NONE)
        correct = match is not Match.NONE
        return EpisodeResult(
            policy=policy.name,
            question=question,
            query=query,
            read_tokens=tools.read_tokens,
            correct=correct,
            reward=reward(correct, tools.read_tokens, config),
            turns=session.turns,
            prompt_tokens=session.prompt_tokens,
            completion_tokens=session.completion_tokens,
            tool_calls=tuple(tools.calls),
            seconds=time.monotonic() - started,
            transcript=tuple(session.transcript()),
            **fields,
        )

    try:
        answer = policy.answer(session, tools, question)
    except Exception as error:  # noqa: BLE001 - episode must record the failure
        return result(None, error=str(error))

    if answer == UNAVAILABLE:
        match = Match.EXACT if reference.unavailable else Match.NONE
        error = None if reference.unavailable else "abstained on an answerable request"
        return result(None, abstained=True, match=match, error=error)
    if not answer:
        return result(None, error="no query")

    try:
        executed = client.execute(answer)
    except (SaleorError, OSError) as error:
        return result(answer, error=f"store: {error}")
    if not executed.ok:
        return result(answer, error="; ".join(executed.messages) or "execution failed")
    # References were stored with the address of the local server taken out of URLs.
    data = stable(executed.data)
    if reference.unavailable:
        # The query runs, so it asks for something else than what was removed.
        return result(answer, answer=data, error="answered a removed feature")
    return result(answer, answer=data, match=grade(reference.answer, data))


def completion_query(message: dict[str, Any]) -> str | None:
    """Extract the answer from an assistant message: a query or ``UNAVAILABLE``."""
    content = message.get("content") or ""
    if content.strip().strip("`.").strip().upper() == UNAVAILABLE:
        return UNAVAILABLE
    query = parse_query(content)
    if query is None:
        return None
    stripped = query.lstrip().lower()
    if not (stripped.startswith("{") or stripped.startswith("query")):
        return None
    return query
