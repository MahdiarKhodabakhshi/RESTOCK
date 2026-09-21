"""One episode: a policy answers a request, the store runs the query, the reward scores it."""

import time
from dataclasses import dataclass
from typing import Any, Protocol

from restock.agent.model import Session, Student
from restock.agent.prompt import parse_query
from restock.agent.tools import SchemaTools, ToolCall
from restock.reward import Match, RewardConfig, cost, grade, reward
from restock.saleor.client import SaleorClient, SaleorError
from restock.tasks.check import stable

DEFAULT_REWARD = RewardConfig()

UNAVAILABLE = "UNAVAILABLE"
"""What a policy answers when the API does not offer what the request asks for."""


@dataclass(frozen=True)
class Reference:
    """What a correct answer to a task is on one release."""

    answer: Any = None
    """The data a correct query returns, if any is known."""
    unavailable: bool = False
    """The release removed what the request needs, and saying so is a correct answer."""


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


@dataclass(frozen=True)
class Verdict:
    """What became of an answer once the store had run it."""

    query: str | None
    match: Match = Match.NONE
    abstained: bool = False
    answer: Any = None
    error: str | None = None


def judge(answer: str | None, client: SaleorClient, reference: Reference) -> Verdict:
    """Run an answer against the store and compare it with the reference.

    Abstaining is right exactly when the reference says the data is gone. A
    query is right when it returns the reference answer, and that also holds
    for data that is marked as gone: every release serves the same store, so an
    agent that finds another way to the same values has answered the request.
    """
    if answer == UNAVAILABLE:
        if reference.unavailable:
            return Verdict(None, Match.EXACT, abstained=True)
        return Verdict(None, abstained=True, error="abstained on an answerable request")
    if not answer:
        return Verdict(None, error="no query")

    try:
        executed = client.execute(answer)
    except (SaleorError, OSError) as error:
        return Verdict(answer, error=f"store: {error}")
    if not executed.ok:
        return Verdict(answer, error="; ".join(executed.messages) or "execution failed")
    # References were stored with the address of the local server taken out of URLs.
    data = stable(executed.data)
    match = grade(reference.answer, data) if reference.answer is not None else Match.NONE
    if match is Match.NONE and reference.unavailable:
        return Verdict(answer, answer=data, error="answered a removed feature")
    return Verdict(answer, match, answer=data)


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
    try:
        verdict = judge(policy.answer(session, tools, question), client, reference)
    except Exception as error:  # noqa: BLE001 - episode must record the failure
        verdict = Verdict(None, error=str(error))

    correct = verdict.match is not Match.NONE
    charged = cost(tools.read_tokens, len(tools.calls), config)
    return EpisodeResult(
        policy=policy.name,
        question=question,
        query=verdict.query,
        read_tokens=tools.read_tokens,
        correct=correct,
        reward=reward(correct, charged, config),
        answer=verdict.answer,
        error=verdict.error,
        match=verdict.match,
        abstained=verdict.abstained,
        turns=session.turns,
        prompt_tokens=session.prompt_tokens,
        completion_tokens=session.completion_tokens,
        tool_calls=tuple(tools.calls),
        seconds=time.monotonic() - started,
        transcript=tuple(session.transcript()),
    )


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
