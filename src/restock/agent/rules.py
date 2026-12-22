"""Rules that decide by hand when the agent uses its tools.

A learned policy decides for itself when to read. A rule takes that one
decision away from the model and leaves it everything else: what to search
for, what to read, and what to write. Each rule stands for one source of
information a policy could act on, so the rules mark out what that source is
worth: nothing at all, the version number, a query that was rejected, and
knowing in advance which requests a version touched.

Where a rule wants an answer from memory, the model gets the same prompt and
the same tools as always and is kept from writing the token that opens a tool
call. Where a rule wants the model to read, the model goes on as the agent
does.
"""

import json
from collections.abc import Callable, Mapping
from typing import Any

from restock.agent.episode import UNAVAILABLE, completion_query
from restock.agent.model import Session, Student
from restock.agent.policies import converse, opening
from restock.agent.prompt import TOOL_SPECS
from restock.agent.signal import VersionSignal
from restock.agent.tools import VALID, SchemaTools

TOOL_CALL = "<tool_call>"
"""What a model of the Qwen3 family writes to open a tool call."""

NEVER = -100.0


def without_tools(token: int) -> dict[int, float]:
    """The bias that keeps a model from opening a tool call, given the id of that token."""
    return {token: NEVER}


def same_release(signal: VersionSignal) -> bool:
    """Whether the API is on the release the model's knowledge is from.

    Patch versions of one release share a schema, so ``3.20.119`` is the
    release a model trained on ``3.20`` knows.
    """
    if signal.trained_on is None:
        return False
    return signal.version.split(".")[:2] == signal.trained_on.split(".")[:2]


class Rule:
    """What the rules share: an answer from memory, and the agent's way of reading."""

    name = "rule"

    def __init__(self, no_tools: Mapping[int, float], *, max_turns: int = 10):
        self.no_tools = dict(no_tools)
        self.max_turns = max_turns

    def from_memory(self, student: Student | Session, messages: list[dict[str, Any]]) -> str | None:
        """The model's answer to the conversation so far when it cannot call a tool."""
        reply = student.complete("", tools=TOOL_SPECS, messages=messages, logit_bias=self.no_tools)
        return completion_query(reply)

    def reading(
        self, student: Student | Session, tools: SchemaTools, messages: list[dict[str, Any]]
    ) -> str | None:
        """The model's answer when it is left to use the tools as it sees fit."""
        return converse(student, tools, messages, self.max_turns)


class NeverRead(Rule):
    """Answer every request from memory."""

    name = "never_read"

    def answer(self, student: Student | Session, tools: SchemaTools, question: str) -> str | None:
        return self.from_memory(student, opening(tools, question))


class ReadOnNewVersion(Rule):
    """Answer from memory on the release the model knows, and read on any other.

    This is what the version number alone allows: it says that something may
    have changed and not whether this request is affected.
    """

    name = "new_version"

    def answer(self, student: Student | Session, tools: SchemaTools, question: str) -> str | None:
        messages = opening(tools, question)
        if same_release(tools.signal):
            return self.from_memory(student, messages)
        return self.reading(student, tools, messages)


class RetryOnRejection(Rule):
    """Write the query from memory, check it, and read only if the check rejects it.

    The check is made by the rule and charged like any other call. A query
    that passes is the answer. After a rejection the model sees the errors and
    goes on as the agent does, which is to read the types they name and to try
    again.
    """

    name = "retry"

    def answer(self, student: Student | Session, tools: SchemaTools, question: str) -> str | None:
        messages = opening(tools, question)
        draft = self.from_memory(student, messages)
        if draft is None or draft == UNAVAILABLE:
            return draft
        verdict = tools.check(draft).text
        messages.extend(_checked(draft, verdict))
        if verdict == VALID:
            return draft
        return self.reading(student, tools, messages)


class ReadIfTouched(Rule):
    """Read exactly when the version changed or removed something the request needs.

    No policy can know that before it has looked. The rule is told, and so
    shows what a perfect decision about when to read would be worth with this
    model doing the reading.
    """

    name = "touched"

    def __init__(
        self,
        no_tools: Mapping[int, float],
        touched: Callable[[str], bool],
        *,
        max_turns: int = 10,
    ):
        super().__init__(no_tools, max_turns=max_turns)
        self.touched = touched
        """Maps a request to whether the version of its episode touched it."""

    def answer(self, student: Student | Session, tools: SchemaTools, question: str) -> str | None:
        messages = opening(tools, question)
        if self.touched(question):
            return self.reading(student, tools, messages)
        return self.from_memory(student, messages)


def _checked(query: str, verdict: str) -> list[dict[str, Any]]:
    """A check of ``query`` and its result, as the conversation records a call of the model."""
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "check", "arguments": json.dumps({"query": query})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": verdict},
    ]


__all__ = [
    "TOOL_CALL",
    "NeverRead",
    "ReadIfTouched",
    "ReadOnNewVersion",
    "RetryOnRejection",
    "Rule",
    "same_release",
    "without_tools",
]
